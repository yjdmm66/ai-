"""Generate an image with CPU text/VAE components and an Ascend FP16 DiT."""

import argparse
import json
import os
import socket
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load, save


HEADER = struct.Struct("!II")


def read_exact(conn, size):
    data = bytearray()
    while len(data) < size:
        chunk = conn.recv(size - len(data))
        if not chunk:
            raise EOFError("The DiT process closed its connection")
        data.extend(chunk)
    return bytes(data)


def receive(conn):
    metadata_size, tensor_size = HEADER.unpack(read_exact(conn, HEADER.size))
    metadata = json.loads(read_exact(conn, metadata_size))
    tensors = load(read_exact(conn, tensor_size)) if tensor_size else {}
    return metadata, tensors


def send(conn, metadata, tensors=None):
    conn.sendall(pack_message(metadata, tensors))


def pack_message(metadata, tensors):
    metadata = json.dumps(metadata).encode("utf-8")
    payload = save(tensors) if tensors else b""
    return HEADER.pack(len(metadata), len(payload)) + metadata + payload


from sp4_experiment import schedule as denoise_schedule_on_device


def run_worker(conn, model_dir, ordinal, dit_mlp_graph=False, rank=0, ranks=1, port=None):
    from qwen21_npu_compat import load_npu_dit_class

    transformer_class = load_npu_dit_class()

    torch.set_num_threads(8)
    torch.npu.set_compile_mode(jit_compile=False)
    device = torch.device(f"npu:{ordinal}")
    torch.npu.set_device(device)
    with ExitStack() as resources:
        if ranks > 1:
            dist = torch.distributed
            dist.init_process_group(
                "hccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank,
                world_size=ranks, timeout=timedelta(seconds=180),
            )
            resources.callback(dist.destroy_process_group)
        run_dit_stage(conn, model_dir, ordinal, device, transformer_class, dit_mlp_graph, rank, ranks)


def run_dit_stage(conn, model_dir, ordinal, device, transformer_class, dit_mlp_graph, rank, ranks):
    from qwen21_npu_compat import use_legacy_attention, use_real_rope

    model = transformer_class.from_pretrained(
        model_dir / "transformer",
        torch_dtype=torch.float16,
        use_safetensors=True,
        local_files_only=True,
        low_cpu_mem_usage=False,
    ).eval()
    from sp4_dmd2_merge import merge_adapter
    merge_adapter(model)
    use_legacy_attention(model)
    use_real_rope(model)
    from sp4_experiment import pack_weights, restore_weight_views
    pack_weights(model)
    from sp4_experiment import prepack_full_mlp
    prepack_full_mlp(model, device)
    model.to(device)
    restore_weight_views(model)
    from sp4_experiment import setup_fp16
    setup_fp16(model)
    if dit_mlp_graph:
        import torchair

        backend = torchair.get_npu_backend()
        for block in model.transformer_blocks:
            block.img_mlp = torch.compile(
                block.img_mlp, backend=backend, fullgraph=True, dynamic=True,
            )
    if ranks > 1:
        from qwen21_dit_parallel import enable_sequence_parallel

        enable_sequence_parallel(model, rank, ranks)
    torch.npu.synchronize(device)
    send(conn, {"device": torch.npu.get_device_name(ordinal), "ordinal": ordinal})

    profile_rpc = os.environ.get("QWEN21_DIT_PROFILE_RPC") == "1"
    cached_embedding = None
    with torch.inference_mode():
        while True:
            metadata, tensors = receive(conn)
            if metadata.get("stop"):
                return
            start = time.perf_counter()
            schedule = metadata.get("denoise_schedule")
            if schedule:
                initial = tensors.pop("hidden_states").to(device=device, dtype=torch.float32)
                timesteps = tensors.pop("timesteps").to(device=device, dtype=torch.float16)
                sigma_deltas = tensors.pop("sigma_deltas").to(device=device, dtype=torch.float32)
            tensors = {
                name: value.to(device=device, dtype=torch.float16 if value.is_floating_point() else value.dtype)
                for name, value in tensors.items()
            }
            if metadata.get("cache_embedding"):
                if "encoder_hidden_states" in tensors:
                    cached_embedding = tensors["encoder_hidden_states"]
                if cached_embedding is None:
                    raise RuntimeError("DiT worker has no cached text embedding")
                tensors["encoder_hidden_states"] = cached_embedding
            if schedule:
                tensors["hidden_states"] = initial
                noise = denoise_schedule_on_device(
                    model, tensors, metadata["img_shapes"], timesteps, sigma_deltas,
                    trace_latents=rank == 0 and metadata.get("trace_latents", False),
                    trace_phase=rank == 0,
                )
            else:
                noise = model(**tensors, img_shapes=metadata["img_shapes"], return_dict=False)[0]
            output = None
            if rank:
                torch.npu.synchronize(device)
            else:
                output = noise.cpu().float().contiguous()
                if not torch.isfinite(output).all():
                    raise RuntimeError("The FP16 DiT returned non-finite values")
            finished = time.perf_counter()
            reply = {"seconds": finished - start}
            if profile_rpc:
                reply.update(worker_received_at=start, worker_finished_at=finished)
            send(conn, reply, {"noise": output} if output is not None else None)


class DiTProcess(torch.nn.Module):
    def __init__(self, model_dir, connections, send_pool=None, cache_embedding=False):
        super().__init__()
        config = json.loads((model_dir / "transformer" / "config.json").read_text(encoding="utf-8"))
        self.config = SimpleNamespace(in_channels=config["in_channels"], causal_condition=config["causal_condition"])
        self.transformer_blocks = range(config["num_layers"])
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self.connections = connections
        self.send_pool = send_pool
        self.cache_embedding = cache_embedding
        self.previous_embedding = None
        self.profile_rpc = os.environ.get("QWEN21_DIT_PROFILE_RPC") == "1"
        self.begin_request()

    def begin_request(self):
        self.previous_call_end = None
        self.call_index = 0

    def cache_context(self, _name):
        return nullcontext()

    def denoise_schedule(
        self, hidden_states, encoder_hidden_states, img_shapes, img_mask,
        timesteps, sigma_deltas, encoder_hidden_states_mask=None, *, trace_latents=False,
    ):
        if timesteps.ndim != 1 or sigma_deltas.shape != timesteps.shape or timesteps.numel() != 2:
            raise ValueError("The device Euler schedule requires 2 timesteps and 2 sigma differences")
        inputs = {
            "hidden_states": hidden_states,
            "encoder_hidden_states": encoder_hidden_states,
            "img_mask": img_mask,
            "encoder_hidden_states_mask": encoder_hidden_states_mask,
            "timesteps": timesteps,
            "sigma_deltas": sigma_deltas,
        }
        request = pack_message(
            {"img_shapes": img_shapes, "denoise_schedule": True, "trace_latents": trace_latents},
            {name: value.detach().cpu().contiguous() for name, value in inputs.items() if value is not None},
        )
        replies = self.exchange(request)
        elapsed = max(metadata["seconds"] for metadata, _ in replies)
        print(f"NPU DiT resident schedule {elapsed:.3f}s", flush=True)
        return replies[0][1]["noise"]

    def send_request(self, request):
        if self.send_pool is None:
            for connection in self.connections:
                connection.sendall(request)
        else:
            sends = [self.send_pool.submit(connection.sendall, request) for connection in self.connections]
            for pending in sends:
                pending.result()

    def exchange(self, request):
        self.send_request(request)
        replies = [receive(connection) for connection in self.connections]
        for metadata, _ in replies:
            if "error" in metadata:
                raise RuntimeError(metadata["error"])
        return replies

    def forward(
        self, hidden_states, encoder_hidden_states, timestep, img_shapes, img_mask,
        encoder_hidden_states_mask=None, attention_kwargs=None, kv_cache=None,
        kv_cache_mode=None, return_dict=False,
    ):
        if attention_kwargs or kv_cache is not None or kv_cache_mode is not None or return_dict:
            raise ValueError("The text-to-image process uses tuple output and no attention overrides or KV cache")
        if self.profile_rpc:
            entered = time.perf_counter()
        inputs = {
            "hidden_states": hidden_states,
            "encoder_hidden_states": encoder_hidden_states,
            "timestep": timestep,
            "img_mask": img_mask,
            "encoder_hidden_states_mask": encoder_hidden_states_mask,
        }
        inputs = {name: value.detach().cpu().contiguous() for name, value in inputs.items() if value is not None}
        metadata = {"img_shapes": img_shapes}
        embedding = inputs["encoder_hidden_states"]
        if self.cache_embedding:
            metadata["cache_embedding"] = True
            previous = self.previous_embedding
            if previous is not None and previous.dtype == embedding.dtype and torch.equal(previous, embedding):
                del inputs["encoder_hidden_states"]
            else:
                # Any failed refresh must be sent again to every rank.
                self.previous_embedding = None
        request = pack_message(metadata, inputs)
        if self.profile_rpc:
            packed = time.perf_counter()
        self.send_request(request)
        if self.profile_rpc:
            sent = time.perf_counter()
        replies = [receive(connection) for connection in self.connections]
        if self.profile_rpc:
            received = time.perf_counter()
        for metadata, _ in replies:
            if "error" in metadata:
                raise RuntimeError(metadata["error"])
        if self.cache_embedding and "encoder_hidden_states" in inputs:
            self.previous_embedding = embedding.clone()
        elapsed = max(metadata["seconds"] for metadata, _ in replies)
        print(f"NPU DiT step {elapsed:.2f}s", flush=True)
        if self.profile_rpc:
            worker_starts = [metadata["worker_received_at"] for metadata, _ in replies]
            worker_ends = [metadata["worker_finished_at"] for metadata, _ in replies]
            gap = None if self.previous_call_end is None else (entered - self.previous_call_end) * 1000
            self.call_index += 1
            print(json.dumps({
                "event": "dit_rpc", "call": self.call_index, "gap_ms": gap,
                "prepare_ms": (packed - entered) * 1000,
                "send_ms": (sent - packed) * 1000,
                "first_worker_start_ms": (min(worker_starts) - entered) * 1000,
                "worker_start_spread_ms": (max(worker_starts) - min(worker_starts)) * 1000,
                "worker_window_ms": (max(worker_ends) - min(worker_starts)) * 1000,
                "reply_tail_ms": (received - max(worker_ends)) * 1000,
                "rpc_ms": (received - entered) * 1000,
                "request_bytes_per_rank": len(request),
            }), flush=True)
            self.previous_call_end = time.perf_counter()
        return (replies[0][1]["noise"],)


@contextmanager
def start_worker(project, model_dir, ordinal, dit_mlp_graph=False, peers=()):
    ordinals = (ordinal, *peers)
    port = None
    if peers:
        with socket.socket() as rendezvous:
            rendezvous.bind(("127.0.0.1", 0))
            port = rendezvous.getsockname()[1]

    connections = []
    processes = []
    with ExitStack() as resources:
        environment = ".npu24-tune" if dit_mlp_graph else ".npu24"
        try:
            for rank, device in enumerate(ordinals):
                client, server = socket.socketpair()
                connections.append(resources.enter_context(client))
                client.settimeout(720)
                with server:
                    command = [
                        "bash", "-c", 'source /usr/local/Ascend/ascend-toolkit/set_env.sh && exec "$@"', "qwen21",
                        str(project / environment / "bin/python"), "-u", str(Path(__file__).resolve()),
                        "--model-dir", str(model_dir), "--npu", str(device), "--worker-fd", str(server.fileno()),
                    ]
                    if dit_mlp_graph:
                        command.append("--dit-mlp-graph")
                    if peers:
                        command.extend(["--rank", str(rank), "--ranks", str(len(ordinals)), "--dist-port", str(port)])
                    processes.append(subprocess.Popen(command, pass_fds=(server.fileno(),)))
            for client in connections:
                ready, _ = receive(client)
                if "error" in ready:
                    raise RuntimeError(ready["error"])
                print(f"DiT ready on {ready['device']} npu:{ready['ordinal']}", flush=True)
            pool = None
            if peers and os.environ.get("QWEN21_DIT_PARALLEL_SEND") == "1":
                pool = resources.enter_context(ThreadPoolExecutor(max_workers=len(ordinals)))
            yield DiTProcess(model_dir, connections, pool, os.environ.get("QWEN21_DIT_CACHE_EMBEDDING") == "1")
        finally:
            for client in connections:
                try:
                    send(client, {"stop": True})
                except OSError:
                    pass
            deadline = time.monotonic() + 20
            for process in processes:
                try:
                    process.wait(timeout=max(0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def main():
    from PIL import Image

    project = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=project / "models/Qwen-Image-2.1")
    parser.add_argument("--output", type=Path, default=project / "qwen21_hybrid_512.png")
    parser.add_argument("--prompt", default="A matte blue ceramic teapot on a pale wooden table, a white cup, soft morning light, simple studio photograph")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--npu", type=int, default=0)
    parser.add_argument("--worker-fd", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--dit-mlp-graph", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--rank", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--ranks", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--dist-port", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_fd is not None:
        with socket.socket(fileno=args.worker_fd) as connection:
            try:
                run_worker(
                    connection, args.model_dir, args.npu, args.dit_mlp_graph,
                    args.rank, args.ranks, args.dist_port,
                )
            except EOFError:
                return
            except Exception as error:
                send(connection, {"error": str(error)})
                raise
        return

    from diffusers import QwenImage21Pipeline

    torch.set_num_threads(16)
    torch.set_num_interop_threads(1)
    start = time.perf_counter()
    with start_worker(project, args.model_dir.resolve(), args.npu) as transformer:
        pipe = QwenImage21Pipeline.from_pretrained(
            args.model_dir, transformer=None, torch_dtype=torch.float32,
            local_files_only=True, use_safetensors=True,
        )
        pipe.register_modules(transformer=transformer)
        with torch.inference_mode():
            image = pipe(
                prompt=args.prompt, width=512, height=512, num_inference_steps=args.steps,
                generator=torch.Generator("cpu").manual_seed(42), use_kv_cache=False,
            ).images[0]
    assert image.size == (512, 512), image.size
    temporary = args.output.with_suffix(".tmp.png")
    image.save(temporary)
    with Image.open(temporary) as reopened:
        reopened.verify()
    temporary.replace(args.output)
    print(f"HYBRID_COMPLETE image={args.output} seconds={time.perf_counter() - start:.2f}", flush=True)


if __name__ == "__main__":
    main()
