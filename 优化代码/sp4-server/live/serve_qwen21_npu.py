"""Loopback-only Qwen-Image-2.1 evaluation API for legacy 32 GB Ascend cards."""

import argparse
import base64
import io
import json
import socket
import subprocess
import time
from functools import partial
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

import torch

from qwen21_http import MODEL_NAME, TURBO_MODEL_NAME, ImageServer, read_keys
from run_qwen21_hybrid import receive, send, start_worker


PROJECT = Path(__file__).resolve().parent


def load_encoder(model_dir, device):
    from transformers import Qwen3VLForConditionalGeneration

    encoder = Qwen3VLForConditionalGeneration.from_pretrained(
        model_dir / "text_encoder",
        torch_dtype=torch.float16,
        attn_implementation="eager",
        local_files_only=True,
        use_safetensors=True,
    ).model.language_model.eval().to(device)

    def encode(input_ids, attention_mask):
        def before_normalization(module, inputs, output):
            return inputs[0]

        hook = encoder.norm.register_forward_hook(before_normalization)
        try:
            result = encoder(
                input_ids=input_ids.to(device),
                attention_mask=attention_mask.to(device),
                use_cache=False,
            )
            return result.last_hidden_state
        finally:
            hook.remove()

    return encode


def load_decoder(model_dir, device):
    from qwen21_npu_compat import load_npu_dit_class

    # Initialize the PyTorch 2.4 Diffusers import shim before importing the VAE package.
    load_npu_dit_class()
    from diffusers.models.autoencoders.autoencoder_kl_qwenimage21 import (
        AutoencoderKLQwenImage21,
        QwenImage21Upsample,
    )

    vae = AutoencoderKLQwenImage21.from_pretrained(
        model_dir / "vae", torch_dtype=torch.float16, use_safetensors=True, local_files_only=True,
    ).eval().to(device)

    def double_pixels(states):
        # At integer 2x scale, nearest and nearest-exact select the same source pixels.
        return torch.nn.functional.interpolate(states, scale_factor=2, mode="nearest")

    for module in vae.modules():
        if isinstance(module, QwenImage21Upsample) and module.scale_factor == (2.0, 2.0):
            module.forward = double_pixels
    vae.enable_tiling(
        tile_sample_min_height=1024, tile_sample_min_width=1024,
        tile_sample_stride_height=960, tile_sample_stride_width=960,
    )

    def decode(latents):
        return vae.decode(latents.to(device=device, dtype=torch.float16), return_dict=False)[0]

    return decode


def run_worker(conn, role, model_dir, ordinal, *, vae_fp16_transfer=False):
    from qwen21_npu_compat import configure_device_api

    configure_device_api()
    torch.set_num_threads(4)
    device = torch.device(f"npu:{ordinal}")
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    run = load_encoder(model_dir, device) if role == "encoder" else load_decoder(model_dir, device)
    torch.npu.synchronize(device)
    send(conn, {"device": str(device)})
    with torch.inference_mode():
        while True:
            metadata, inputs = receive(conn)
            if metadata.get("stop"):
                return
            started = time.perf_counter()
            output = run(**inputs)
            if output.device != device:
                raise RuntimeError(f"{role} returned a tensor on {output.device}")
            output = output.cpu()
            # Preserve the existing pixel values if a decoder returns another dtype.
            if not (role == "decoder" and vae_fp16_transfer and output.dtype == torch.float16):
                output = output.float()
            output = output.contiguous()
            if not torch.isfinite(output).all():
                raise RuntimeError(f"{role} returned non-finite values")
            send(conn, {"seconds": time.perf_counter() - started}, {"output": output})


@contextmanager
def start_stage(role, model_dir, ordinal, *, vae_fp16_transfer=False):
    client, worker = socket.socketpair()
    with client, worker:
        client.settimeout(720)
        environment = ".npu-encoder" if role == "encoder" else ".npu24"
        command = [
            "bash", "-c", 'source /usr/local/Ascend/ascend-toolkit/set_env.sh && exec "$@"', "qwen21",
            str(PROJECT / environment / "bin/python"), "-u", str(Path(__file__).resolve()),
            "--model-dir", str(model_dir), "--worker-role", role, "--worker-npu", str(ordinal),
            "--worker-fd", str(worker.fileno()),
        ]
        if role == "decoder" and vae_fp16_transfer:
            command.append("--vae-fp16-transfer")
        process = subprocess.Popen(command, pass_fds=(worker.fileno(),))
        worker.close()
        try:
            ready, _ = receive(client)
            if "error" in ready:
                raise RuntimeError(ready["error"])
            print(f"{role} ready on {ready['device']}", flush=True)
            yield client
        finally:
            client.close()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


class StageProcess(torch.nn.Module):
    device = torch.device("cpu")
    dtype = torch.float32

    def __init__(self, conn, role):
        super().__init__()
        self.conn = conn
        self.role = role

    def call(self, **inputs):
        send(self.conn, {}, {name: value.contiguous() for name, value in inputs.items()})
        metadata, tensors = receive(self.conn)
        if "error" in metadata:
            raise RuntimeError(metadata["error"])
        print(f"NPU {self.role} {metadata['seconds']:.2f}s", flush=True)
        return tensors["output"]


class EncoderProcess(StageProcess):
    def __init__(self, conn):
        super().__init__(conn, "encoder")
        # The upstream pipeline installs a norm hook. The worker captures these states on NPU.
        self.model = SimpleNamespace(norm=torch.nn.Identity())

    def forward(self, input_ids, attention_mask, output_hidden_states, mm_token_type_ids=None):
        states = self.call(input_ids=input_ids, attention_mask=attention_mask)
        return SimpleNamespace(hidden_states=(states,))


class DecoderProcess(StageProcess):
    def __init__(self, conn, model_dir):
        super().__init__(conn, "decoder")
        config = (model_dir / "vae/config.json").read_text(encoding="utf-8")
        self.config = SimpleNamespace(**json.loads(config))

    def decode(self, latents, return_dict=False):
        return (self.call(latents=latents).float(),)


class ResidentScheduleComplete(Exception):
    def __init__(self, latents):
        super().__init__("The resident Turbo scheduler finished")
        self.latents = latents


def run_resident_pipeline(pipeline, options):
    scheduler = pipeline.scheduler
    transformer = pipeline.transformer

    def run_steps(module, args, kwargs):
        if args or any(len(shapes) != 1 for shapes in kwargs["img_shapes"]):
            raise ValueError("The resident schedule expects text-to-image transformer inputs")
        timesteps = scheduler.timesteps / 1000
        if scheduler.sigmas.tolist() != [1.0, 0.5, 0.0]:
            raise RuntimeError(f"Unexpected distilled sigma schedule: {scheduler.sigmas.tolist()}")
        sigma_deltas = scheduler.sigmas[1:] - scheduler.sigmas[:-1]
        latents = module.denoise_schedule(
            kwargs["hidden_states"], kwargs["encoder_hidden_states"], kwargs["img_shapes"],
            kwargs["img_mask"], timesteps, sigma_deltas, kwargs.get("encoder_hidden_states_mask"),
        )
        raise ResidentScheduleComplete(latents)

    # Let the standard pipeline encode the prompt and prepare its exact latent and sigma schedule.
    with transformer.register_forward_pre_hook(run_steps, with_kwargs=True):
        try:
            pipeline(**options)
        except ResidentScheduleComplete as result:
            return result.latents
        finally:
            pipeline._current_timestep = None
            pipeline.maybe_free_model_hooks()
    raise RuntimeError("The pipeline returned without dispatching the resident schedule")


def generate_image(pipeline, request, prompt_inputs=None, output_type="pil", resident_schedule=False):
    started = time.perf_counter()
    pipeline.transformer.begin_request()
    if prompt_inputs is None:
        prompt_inputs = {"prompt": request.prompt}
    options = dict(
        **prompt_inputs,
        width=request.width,
        height=request.height,
        num_inference_steps=request.steps,
        true_cfg_scale=request.true_cfg_scale,
        negative_prompt=request.negative_prompt,
        generator=torch.Generator("cpu").manual_seed(request.seed),
        use_kv_cache=False,
        output_type=output_type,
    )
    with torch.inference_mode():
        if resident_schedule:
            latents = run_resident_pipeline(pipeline, options)
            images = latents if output_type == "latent" else (decode_image(pipeline, latents, request),)
        else:
            images = pipeline(**options).images
    inference_seconds = time.perf_counter() - started
    if output_type == "latent":
        return images, inference_seconds
    image = images[0]
    if image.size != (request.width, request.height):
        raise RuntimeError(f"Unexpected image dimensions: {image.size}")
    return image, inference_seconds


@torch.inference_mode()
def decode_image(pipeline, packed, request):
    vae = pipeline.vae
    latents = pipeline._unpack_latents(packed, request.height, request.width, pipeline.vae_scale_factor).to(vae.dtype)
    mean = latents.new_tensor(vae.config.latents_mean).view(1, vae.config.z_dim, 1, 1, 1)
    std = latents.new_tensor(vae.config.latents_std).view_as(mean)
    pixels = vae.decode(latents * std + mean, return_dict=False)[0][:, :, 0]
    image = pipeline.image_processor.postprocess(pixels, output_type="pil")[0]
    if image.size != (request.width, request.height):
        raise RuntimeError(f"Unexpected image dimensions: {image.size}")
    return image


def prepare_text(pipeline, encoder_lock, request):
    with encoder_lock, torch.inference_mode():
        embeddings, mask, image_mask = pipeline.encode_prompt(request.prompt, device=torch.device("cpu"))
        if image_mask is not None and image_mask.any():
            return request, None
    return request, {"prompt_embeds": embeddings, "prompt_embeds_mask": mask}


def generate_prepared_image(pipeline, encoder_lock, prepared, output_type="pil", resident_schedule=False):
    request, prompt_inputs = prepared
    if prompt_inputs is None:
        with encoder_lock:
            return generate_image(pipeline, request, output_type=output_type, resident_schedule=resident_schedule)
    return generate_image(pipeline, request, prompt_inputs, output_type, resident_schedule)


def encode_png(image, *, compress_level=6):
    with io.BytesIO() as png:
        image.save(png, format="PNG", compress_level=compress_level)
        return base64.b64encode(png.getvalue()).decode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--variant", choices=("base", "turbo"), default="base")
    parser.add_argument("--devices", type=int, nargs=3, default=[1, 2, 3], metavar=("DIT", "ENCODER", "VAE"))
    parser.add_argument("--dit-share-devices", action="store_true", help="Allow text and VAE stages to share DiT devices")
    parser.add_argument(
        "--dit-peers", type=int, nargs="+", default=[], metavar="NPU",
        help="One, three or seven extra devices for DiT sequence parallelism",
    )
    parser.add_argument("--steps", type=int, help="Default request step count (base 40, Turbo fixed at 8)")
    parser.add_argument(
        "--dit-mlp-graph", action="store_true",
        help="Enable TorchAir graph execution for DiT feed-forward layers using .npu24-tune",
    )
    parser.add_argument("--port", type=int, default=8092)
    parser.add_argument("--pipeline-text", action="store_true", help="Overlap Turbo prompt encoding with the previous request")
    parser.add_argument("--pipeline-vae", action="store_true", help="Decode the previous image during the next diffusion request")
    parser.add_argument("--dit-resident-schedule", action="store_true", help="Run all eight Turbo denoising steps in one DiT request")
    parser.add_argument("--vae-fp16-transfer", action="store_true", help="Keep FP16 VAE output in FP16 during local transfer")
    parser.add_argument("--png-compress-level", type=int, choices=range(10), default=6, help="Lossless PNG compression level (default: 6)")
    parser.add_argument("--api-key-file", type=Path, help="JSON mapping client names to Bearer tokens")
    parser.add_argument("--rate-limit", type=int, default=10, help="Admitted requests per client per minute")
    parser.add_argument("--max-pending", type=int, default=1, help="Requests allowed to wait for inference")
    parser.add_argument("--queue-timeout", type=int, default=240, help="Maximum wait for an inference slot in seconds")
    parser.add_argument("--worker-role", choices=("encoder", "decoder"), help=argparse.SUPPRESS)
    parser.add_argument("--worker-npu", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--worker-fd", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    model_name = TURBO_MODEL_NAME if args.variant == "turbo" else MODEL_NAME
    model_dir = (args.model_dir or PROJECT / "models" / model_name.split("/")[-1]).resolve()
    if args.worker_fd is not None:
        with socket.socket(fileno=args.worker_fd) as worker:
            try:
                run_worker(
                    worker, args.worker_role, model_dir, args.worker_npu, vae_fp16_transfer=args.vae_fp16_transfer,
                )
            except EOFError:
                return
            except Exception as error:
                send(worker, {"error": str(error)})
                raise
        return
    steps = args.steps if args.steps is not None else (8 if args.variant == "turbo" else 40)
    dit_npu, encoder_npu, vae_npu = args.devices
    dit_group = (dit_npu, *args.dit_peers)
    auxiliary = {encoder_npu, vae_npu}
    if min(*dit_group, *auxiliary) < 0 or not 1 <= steps <= 50:
        parser.error("Supply non-negative device ordinals and between 1 and 50 steps")
    if len(dit_group) not in (1, 2, 4, 8) or len(set(dit_group)) != len(dit_group):
        parser.error("Supply one, two, four or eight distinct DiT devices")
    if len(auxiliary) != 2:
        parser.error("Use different devices for the text encoder and VAE")
    if len(dit_group) < 8 and auxiliary.intersection(dit_group) and not args.dit_share_devices:
        parser.error("Use separate stage devices or pass --dit-share-devices to share DiT devices")
    if args.variant == "turbo" and steps != 2:
        parser.error("This distilled checkpoint uses 2 steps")
    if args.pipeline_text and args.variant != "turbo":
        parser.error("--pipeline-text is available for the Turbo text-to-image service")
    if args.dit_resident_schedule and args.variant != "turbo":
        parser.error("--dit-resident-schedule requires the Turbo text-to-image checkpoint")
    if args.dit_mlp_graph and not (PROJECT / ".npu24-tune/bin/python").is_file():
        parser.error("--dit-mlp-graph requires the isolated .npu24-tune environment")

    if args.api_key_file is None or not 0 <= args.max_pending <= 16 or not 1 <= args.rate_limit <= 1000 or not 1 <= args.queue_timeout <= 3600:
        parser.error("Supply --api-key-file and valid rate, queue size and timeout limits")
    try:
        keys = read_keys(args.api_key_file)
        sample_sigmas = json.loads((model_dir / "model_index.json").read_text(encoding="utf-8")).get("sample_sigmas")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.variant == "turbo":
        sample_sigmas = [1.0, 0.5]
    elif sample_sigmas is not None:
        parser.error("This checkpoint has a fixed sampling schedule. Start the service with --variant turbo")

    from diffusers import FlowMatchEulerDiscreteScheduler, QwenImage21Pipeline
    from transformers import Qwen3VLProcessor

    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        model_dir / "scheduler", use_dynamic_shifting=False, shift=1.0, shift_terminal=None,
    )
    if args.dit_resident_schedule and scheduler.config.get("stochastic_sampling", False):
        parser.error("--dit-resident-schedule requires deterministic Euler updates")
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    with (
        start_worker(PROJECT, model_dir, dit_npu, args.dit_mlp_graph, args.dit_peers) as transformer,
        start_stage("encoder", model_dir, encoder_npu) as encoder,
        start_stage("decoder", model_dir, vae_npu, vae_fp16_transfer=args.vae_fp16_transfer) as decoder,
    ):
        pipeline = QwenImage21Pipeline(
            scheduler=scheduler,
            vae=DecoderProcess(decoder, model_dir),
            text_encoder=EncoderProcess(encoder),
            processor=Qwen3VLProcessor.from_pretrained(model_dir / "processor", local_files_only=True),
            transformer=transformer,
            sample_sigmas=sample_sigmas,
        )
        pipeline.set_progress_bar_config(disable=True)
        output_type = "latent" if args.pipeline_vae else "pil"
        generation_options = {"output_type": output_type, "resident_schedule": args.dit_resident_schedule}
        generate = partial(generate_image, pipeline, **generation_options)
        decode = partial(decode_image, pipeline) if args.pipeline_vae else None
        prepare = None
        if args.pipeline_text:
            encoder_lock = Lock()
            generate = partial(generate_prepared_image, pipeline, encoder_lock, **generation_options)
            prepare = partial(prepare_text, pipeline, encoder_lock)
        with ImageServer(
            args.port, generate, keys,
            args.rate_limit, args.max_pending, args.queue_timeout, steps, model_name,
            encode=partial(encode_png, compress_level=args.png_compress_level), prepare=prepare, decode=decode,
        ) as server:
            print(f"API_READY port={server.server_port} steps={steps} model={model_name}", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass



if __name__ == "__main__":
    main()
