"""Compare pipeline schedules on one warm, isolated four-card image service."""

import argparse
import base64
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import signal
import socket
import statistics
import struct
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


MODES = ("serial", "text", "vae", "both")
EXPERIMENTAL_MODES = ("deadline", "stagger", "prefetch", "prefetch_guarded")
RUNTIME_MODES = ("host_sync", "host_overlap", "resident_sync", "resident_overlap")
SIZES = ("512x512", "1024x1024", "2048x2048")
SERVICE_FILES = ("serve_qwen21_npu.py", "run_qwen21_hybrid.py", "qwen21_dit_parallel.py",
                 "qwen21_http.py", "qwen21_npu_compat.py")
PROMPTS = (
    "一张茶馆海报，标题写「春日茶事」，左边一只茶杯，右边一只茶杯，桌面中央一只青瓷茶壶。",
    "白底菜单，左对齐写四行中文「今日特价」「拿铁 18 元」「美式 12 元」「营业 08:30–18:00」。",
    "白盘上排三个红苹果，下排两个绿梨。正上方俯拍，五个水果互不遮挡。",
    "A brass lamp behind an open book, a ceramic cup resting on the book, and a fern to its right. Warm side light, with clearly visible paper fibers.",
)


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Unexpected server source around {before!r}")
    return source.replace(before, after, 1)


def install_probe(path):
    source = path.read_text(encoding="utf-8")
    edits = (
        ("from concurrent.futures import ThreadPoolExecutor", "from concurrent.futures import Future, ThreadPoolExecutor"),
        ("import math\n", "import math\nimport os\nfrom itertools import count\nfrom pathlib import Path\n"
         "from queue import PriorityQueue\nfrom threading import Thread\n"),
        ("class ImageServer(ThreadingHTTPServer):", '''def measured_stage(name, request, function, *args):
    start = time.monotonic_ns()
    output = function(*args)
    end = time.monotonic_ns()
    record = json.dumps({"stage": name, "seed": request.seed,
          "size": f"{request.width}x{request.height}", "start_ns": start, "end_ns": end})
    os.write(1, ("STAGE " + record + chr(10)).encode())
    return output


class DeadlineExecutor:
    """One DiT worker with stable ordering by absolute request deadline."""

    def __init__(self):
        self.queue = PriorityQueue()
        self.sequence = count()
        self.worker = Thread(target=self.work, name="image-deadline")
        self.worker.start()

    def submit(self, deadline, function, *args):
        result = Future()
        self.queue.put((deadline, next(self.sequence), result, function, args))
        return result

    def work(self):
        while True:
            _, _, result, function, args = self.queue.get()
            if result is None:
                return
            if result.set_running_or_notify_cancel():
                try:
                    result.set_result(function(*args))
                except BaseException as error:
                    result.set_exception(error)

    def shutdown(self):
        self.queue.put((float("inf"), next(self.sequence), None, None, None))
        self.worker.join()


class ImageServer(ThreadingHTTPServer):'''),
        ('        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="image")',
         '        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="image")\n'
         '        self.deadline_executor = DeadlineExecutor()\n'
         '        self.deadlines = json.loads(os.environ["QWEN21_ABLATION_DEADLINES"])\n'
         '        self.vae_window = None\n'
         '        self.prefetch_pending = {}\n'
         '        self.prefetch_dit_active = False\n'
         '        self.prefetch_decoder = None'),
        ("        self.executor.shutdown(cancel_futures=True)\n",
         "        self.executor.shutdown(cancel_futures=True)\n        self.deadline_executor.shutdown()\n"),
        ("            try:\n                if self.preparer is not None:",
         "            try:\n                mode = Path(os.environ['QWEN21_ABLATION_MODE']).read_text().strip()\n"
         "                if mode in ('text', 'both', 'stagger'):"),
        ("                future = self.executor.submit(self.run, started, submitted, arguments, prepared)",
         "                args = (started, submitted, arguments, prepared, mode)\n"
         "                if mode == 'deadline':\n"
         "                    deadline = submitted + self.deadlines[f'{arguments.width}x{arguments.height}'] / 1000\n"
         "                    future = self.deadline_executor.submit(deadline, self.run, *args)\n"
         "                else:\n"
         "                    if mode in ('prefetch', 'prefetch_guarded'):\n"
         "                        self.prefetch_pending[started] = [arguments, mode, None]\n"
         "                        self.prefetch_next()\n"
         "                    future = self.executor.submit(self.run, *args)"),
        ("            if self.decoder is not None:\n                output, inference = output.result()",
         "            if isinstance(output, Future):\n                output, inference = output.result()"),
        ("return self.prepare(arguments), time.monotonic() - started",
         "return measured_stage('text', arguments, self.prepare, arguments), time.monotonic() - started"),
        ("def decode_request(self, output, arguments, inference_start):",
         "def decode_request(self, output, arguments, inference_start, window=None):"),
        ("image = self.decode(output, arguments)",
         "image = measured_stage('vae', arguments, self.decode, output, arguments)"),
        ("        try:\n            image = measured_stage('vae', arguments, self.decode, output, arguments)",
         "        try:\n            if window is not None:\n"
         "                window['started'] = time.monotonic()\n"
         "                window['ready'].set()\n"
         "            image = measured_stage('vae', arguments, self.decode, output, arguments)"),
        ("def run(self, started, submitted, arguments, prepared):",
         '''def prefetch_next(self):
        # Called under admit_lock. Only the first pending request may be encoded.
        if not self.prefetch_dit_active or not self.prefetch_pending:
            return
        job = next(iter(self.prefetch_pending.values()))
        request, policy, encoding = job
        decoder = self.prefetch_decoder
        if encoding is None and (policy == 'prefetch' or decoder is None or decoder.done()):
            job[2] = self.preparer.submit(self.prepare_request, request)

    def prefetch_after_decode(self, _):
        with self.admit_lock:
            self.prefetch_next()

    def run(self, started, submitted, arguments, prepared, mode):'''),
        ("        started.set()\n        now = time.monotonic()",
         "        started.set()\n"
         "        prefetch = mode in ('prefetch', 'prefetch_guarded')\n"
         "        if prefetch:\n"
         "            with self.admit_lock:\n"
         "                _, _, prepared = self.prefetch_pending.pop(started)\n"
         "        now = time.monotonic()"),
        ("            self.slots.release()\n\n    def prepare_request",
         "            if mode in ('prefetch', 'prefetch_guarded'):\n"
         "                with self.admit_lock:\n"
         "                    queued = self.prefetch_pending.pop(started, None)\n"
         "                if queued is not None and queued[2] is not None:\n"
         "                    queued[2].cancel()\n"
         "            self.slots.release()\n\n    def prepare_request"),
        ("            if prepared is not None:\n                arguments, text_seconds = prepared.result()",
         "            if prepared is None:\n                arguments, text_seconds = self.prepare_request(request)\n"
         "            else:\n                arguments, text_seconds = prepared.result()"),
        ("            output, inference_seconds = self.generate(arguments)\n"
         "            if self.decoder is not None:\n"
         "                output = self.decoder.submit(self.decode_request, output, request, inference_start)",
         "            if mode == 'stagger' and self.vae_window is not None:\n"
         "                window, previous = self.vae_window\n"
         "                if not previous.done() and window['ready'].wait(0.015):\n"
         "                    now = time.monotonic()\n"
         "                    deadline = submitted + self.deadlines[f'{request.width}x{request.height}'] / 1000\n"
         "                    projected = 1.85 if request.width >= 1024 else 0.65\n"
         "                    lead = 0.080 if window['width'] >= 1024 else 0.030\n"
         "                    delay = min(window['started'] + lead - now, deadline - now - projected)\n"
         "                    if delay > 0 and not previous.done():\n"
         "                        time.sleep(delay)\n"
         "            if prefetch:\n"
         "                with self.admit_lock:\n"
         "                    self.prefetch_dit_active = True\n"
         "                    self.prefetch_next()\n"
         "            try:\n"
         "                output, inference_seconds = measured_stage('dit', request, self.generate, arguments)\n"
         "            finally:\n"
         "                if prefetch:\n"
         "                    with self.admit_lock:\n"
         "                        self.prefetch_dit_active = False\n"
         "            if mode == 'stagger':\n"
         "                window = {'ready': Event(), 'width': request.width}\n"
         "                output = self.decoder.submit(self.decode_request, output, request, inference_start, window)\n"
         "                self.vae_window = (window, output)\n"
         "            elif prefetch or mode in ('vae', 'both', 'deadline'):\n"
         "                output = self.decoder.submit(self.decode_request, output, request, inference_start)\n"
         "                if prefetch:\n"
         "                    with self.admit_lock:\n"
         "                        self.prefetch_decoder = output\n"
         "                    output.add_done_callback(self.prefetch_after_decode)\n"
         "            else:\n"
         "                output, inference_seconds = self.decode_request(output, request, inference_start)"),
    )
    for before, after in edits:
        source = replace_once(source, before, after)
    compile(source, str(path), "exec")
    path.write_text(source, encoding="utf-8")


def request(port, token, model, prompt, size, seed, image_path=None, *, include_png=False):
    body = json.dumps({"model": model, "size": size, "prompt": prompt, "seed": seed, "true_cfg_scale": 1}).encode()
    call = Request(f"http://127.0.0.1:{port}/v1/images/generations", body,
                   {"Content-Type": "application/json", "Authorization": f"Bearer {token}"})
    try:
        with urlopen(call, timeout=180) as response:
            data, = json.load(response)["data"]
            completed = time.monotonic_ns()
            fields = {name.strip(): float(value) for name, value in
                      (item.split(";dur=") for item in response.headers["Server-Timing"].split(","))}
        raw = base64.b64decode(data["b64_json"], validate=True)
        expected = tuple(map(int, size.split("x")))
        if (len(raw) < 24 or raw[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR"
                or struct.unpack(">II", raw[16:24]) != expected):
            raise ValueError("Unexpected PNG or image size")
        if image_path is not None:
            image_path.write_bytes(raw)
        row = {"status": "ok", "completed_ns": completed, "server_ms": fields,
               "png_sha256": hashlib.sha256(raw).hexdigest()}
        if include_png:
            row["png"] = raw
        return row
    except HTTPError as error:
        body = error.read()
        try:
            code = json.loads(body).get("error", {}).get("code", "unknown")
        except ValueError:
            code = "unknown"
        status = f"http_{error.code}:{code}"
    except (URLError, OSError, ValueError) as error:
        status = type(error).__name__
    return {"status": status, "completed_ns": time.monotonic_ns()}


def percentiles(values):
    values = sorted(values)
    if not values:
        return {}
    return {"p50": statistics.median(values),
            **{f"p{p}": values[math.ceil(len(values) * p / 100) - 1] for p in (95, 99)}}


def arrivals(rate, seconds, burst):
    count = math.floor(rate * seconds / 60)
    if count == 0:
        raise ValueError("Workload has no arrivals")
    interval = 60 / rate
    return [index // burst * interval * burst for index in range(count)]


def paced(args, token, model, mode, workload, repeat, prompts):
    rate, burst, sizes = workload
    offsets = arrivals(rate, args.seconds, burst)
    begin = time.monotonic_ns()

    def call(index, planned, prompt, size, seed):
        dispatched = time.monotonic_ns()
        row = request(args.port, token, model, prompt, size, seed)
        row.update(index=index, size=size, seed=seed, planned_ns=planned, dispatched_ns=dispatched)
        row["latency_ms"] = (row["completed_ns"] - planned) / 1e6
        return row

    with ThreadPoolExecutor(max_workers=48) as pool:
        pending = []
        for index, offset in enumerate(offsets):
            planned = begin + round(offset * 1e9)
            delay = (planned - time.monotonic_ns()) / 1e9
            if delay > 0:
                time.sleep(delay)
            size = sizes[index % len(sizes)]
            prompt = prompts[(index // len(sizes)) % len(prompts)]
            seed = args.seed + repeat * 10000 + index
            pending.append(pool.submit(call, index, planned, prompt, size, seed))
        rows = [future.result() for future in pending]
    finished = time.monotonic_ns()
    elapsed = max(args.seconds, (finished - begin) / 1e9)
    succeeded = [row for row in rows if row["status"] == "ok"]
    deadlines = dict(zip(args.sizes, args.deadline_ms))
    ontime = [row for row in succeeded if row["latency_ms"] <= deadlines[row["size"]]]
    return {"mode": mode, "rate": rate, "burst_size": burst, "sizes": sizes, "repeat": repeat,
            "start_ns": begin, "end_ns": finished,
            "elapsed_seconds": elapsed, "outcomes": dict(Counter(row["status"] for row in rows)),
            "success_per_minute": len(succeeded) * 60 / elapsed,
            "on_time_per_minute": len(ontime) * 60 / elapsed,
            "deadline_miss_fraction": 1 - len(ontime) / len(rows),
            "success_e2e_ms": percentiles(row["latency_ms"] for row in succeeded),
            "client_dispatch_ms": percentiles((row["dispatched_ns"] - row["planned_ns"]) / 1e6 for row in rows),
            "rows": rows}


def trace_window(log_path, start_ns, end_ns):
    decoder = json.JSONDecoder()
    records = []
    with log_path.open(encoding="utf-8", errors="replace") as log:
        for line in log:
            for match in re.finditer(r'STAGE (?=\{)', line):
                event, _ = decoder.raw_decode(line[match.end():])
                if start_ns <= event["start_ns"] <= end_ns:
                    records.append(event)
    return records


def interval_overlap_ns(*events):
    return max(0, min(event["end_ns"] for event in events) - max(event["start_ns"] for event in events))


def add_stage_metrics(run, events):
    run["stage_events"] = events
    run["stage_ms"] = {stage: percentiles((event["end_ns"] - event["start_ns"]) / 1e6
                       for event in events if event["stage"] == stage) for stage in ("text", "dit", "vae")}
    # Label overlap against stages from other requests using the actual execution intervals.
    buckets = {name: [] for name in MODES}
    pairwise = {"dit_with_text_ms": [], "dit_with_vae_ms": [], "text_and_vae_within_dit_ms": [],
                "vae_start_before_dit_ms": [], "dit_with_disjoint_text_and_vae_ms": []}
    for dit in (event for event in events if event["stage"] == "dit"):
        shared = [stage for stage in events if stage["stage"] != "dit" and stage["seed"] != dit["seed"]
                  and interval_overlap_ns(stage, dit)]
        sharing = {stage["stage"] for stage in shared}
        label = "both" if len(sharing) == 2 else next(iter(sharing), "serial")
        dit_ms = (dit["end_ns"] - dit["start_ns"]) / 1e6
        buckets[label].append(dit_ms)
        text = [stage for stage in shared if stage["stage"] == "text"]
        vae = [stage for stage in shared if stage["stage"] == "vae"]
        if text:
            pairwise["dit_with_text_ms"].append(sum(interval_overlap_ns(dit, stage) for stage in text) / 1e6)
        if vae:
            pairwise["dit_with_vae_ms"].append(sum(interval_overlap_ns(dit, stage) for stage in vae) / 1e6)
            for stage in vae:
                pairwise["vae_start_before_dit_ms"].append((dit["start_ns"] - stage["start_ns"]) / 1e6)
        if text and vae:
            simultaneous = sum(interval_overlap_ns(dit, t, v) for t in text for v in vae)
            if simultaneous:
                pairwise["text_and_vae_within_dit_ms"].append(simultaneous / 1e6)
            else:
                pairwise["dit_with_disjoint_text_and_vae_ms"].append(dit_ms)
    run["dit_ms_by_actual_overlap"] = {name: {"count": len(values), **percentiles(values)}
                                        for name, values in buckets.items()}
    run["overlap_intervals"] = {name: {"count": len(values), **percentiles(values)}
                                for name, values in pairwise.items()}


def wait_ready(port, process):
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline and process.poll() is None:
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2):
                return
        except (URLError, TimeoutError):
            time.sleep(1)
    raise RuntimeError(f"Isolated service did not start (status {process.poll()})")


def set_mode(path, mode):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(mode, encoding="ascii")
    temporary.replace(path)


def save_report(path, report):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def occupied_devices(output, selected):
    health = set(re.findall(r"(?m)^\|\s*(\d+)\s+\S+\s*\|\s*OK\s*\|", output))
    if not set(selected) <= health or "Process id" not in output:
        raise RuntimeError("Unable to verify the selected NPU devices are healthy and inspect their processes")
    active = re.findall(r"(?m)^\|\s*(\d+)\s+\d+\s*\|\s*\d+\s*\|", output)
    return sorted(set(active).intersection(selected), key=int)


def copy_service(snapshot, work, checkpoint):
    names = SERVICE_FILES
    if checkpoint == "dmd2":
        names += ("sp4_dmd2_merge.py", "sp4_experiment.py")
    for name in names:
        shutil.copy2(snapshot / name, work / name)
    if checkpoint == "turbo":
        sys.path.insert(0, str(snapshot))
        try:
            from benchmark_qwen21_sp4_fp16_api import edit
            from benchmark_qwen21_sp4_mlp_nz_api import install_full_mlp_prepack
            edit(work)
            install_full_mlp_prepack(work)
        finally:
            sys.path.pop(0)
    install_probe(work / "qwen21_http.py")


def install_runtime_probe(work):
    service = work / "serve_qwen21_npu.py"
    source = service.read_text(encoding="utf-8")
    source = replace_once(
        source, '    request, prompt_inputs = prepared\n',
        '    request, prompt_inputs = prepared\n'
        '    mode = Path(os.environ["QWEN21_ABLATION_MODE"]).read_text().strip()\n'
        '    resident_schedule = mode.startswith("resident_")\n',
    )
    if "\nimport os\n" not in source:
        source = replace_once(source, "\nimport argparse\n", "\nimport argparse\nimport os\n")
    compile(source, str(service), "exec")
    service.write_text(source, encoding="utf-8")

    worker = work / "run_qwen21_hybrid.py"
    source = worker.read_text(encoding="utf-8")
    source = replace_once(
        source, '    cached_embedding = None\n    with torch.inference_mode():',
        '    cached_embedding = None\n'
        '    mode_path = Path(os.environ["QWEN21_ABLATION_MODE"])\n'
        '    attention_processors = [block.block.attn.processor for block in model.transformer_blocks]\n'
        '    overlap_prefix = None\n'
        '    with torch.inference_mode():',
    )
    source = replace_once(
        source, '            schedule = metadata.get("denoise_schedule")',
        '            mode = mode_path.read_text().strip()\n'
        '            enabled = mode.endswith("_overlap")\n'
        '            if overlap_prefix != enabled:\n'
        '                for processor in attention_processors:\n'
        '                    processor.overlap_prefix = enabled\n'
        '                overlap_prefix = enabled\n'
        '            schedule = metadata.get("denoise_schedule")',
    )
    compile(source, str(worker), "exec")
    worker.write_text(source, encoding="utf-8")


def main(*, modes=MODES, run_window=paced, service_mode=None, prompt_set=PROMPTS):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--snapshot", required=True, type=Path,
                        help="Patched DMD2 snapshot or original source archive for Turbo")
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--prompts", type=Path, help="JSON array of prompts shared by all schedules")
    parser.add_argument("--checkpoint", choices=("dmd2", "turbo"), default="dmd2")
    parser.add_argument("--port", type=int, default=18237)
    parser.add_argument("--device-offset", type=int, choices=(0, 4), default=4)
    parser.add_argument("--text-rank", type=int, choices=range(4), default=3,
                        help="DiT rank sharing its card with the text encoder")
    parser.add_argument("--vae-rank", type=int, choices=range(4), default=2,
                        help="DiT rank sharing its card with the VAE decoder")
    parser.add_argument("--seconds", type=int, default=30)
    parser.add_argument("--rates", nargs="+", type=int, default=[20, 32, 44])
    parser.add_argument("--workload", action="append", default=[], metavar="RATE:BURST:SIZES",
                        help="Override the rate sweep with a workload, e.g. 44:3:512x512,1024x1024")
    parser.add_argument("--sizes", nargs="+", choices=SIZES, default=["1024x1024"])
    parser.add_argument("--deadline-ms", nargs="+", type=int, default=[2500])
    parser.add_argument("--repeat", type=int, default=1)
    choices = modes if service_mode else MODES + EXPERIMENTAL_MODES + RUNTIME_MODES
    parser.add_argument("--modes", nargs="+", choices=choices, default=modes)
    parser.add_argument("--burst", type=int, default=1)
    parser.add_argument("--seed", type=int, default=120000)
    parser.add_argument("--capture", type=int, default=0, help="Save this many matched images per schedule")
    parser.add_argument("--resume-from", type=Path, help="Reuse completed windows from a matching experiment")
    args = parser.parse_args()
    if (len(args.sizes) != len(args.deadline_ms) or len(set(args.sizes)) != len(args.sizes)
            or min(*args.rates, *args.deadline_ms, args.repeat, args.seconds, args.burst) <= 0):
        parser.error("Provide one positive deadline per distinct size and positive workload settings")
    if max(args.rates) * args.seconds / 60 >= 10000 or args.capture < 0:
        parser.error("Workload must contain fewer than 10000 requests per window and a nonnegative capture count")
    if len(set(args.modes)) != len(args.modes):
        parser.error("Each schedule may be selected only once")
    runtime_modes = any(mode in RUNTIME_MODES for mode in args.modes)
    if runtime_modes and not set(args.modes) <= set(RUNTIME_MODES):
        parser.error("Select runtime arms separately from request-pipeline arms")
    workloads = [(rate, args.burst, args.sizes) for rate in args.rates]
    if args.workload:
        workloads = []
        for value in args.workload:
            try:
                rate, burst, sizes = value.split(":")
                sizes = sizes.split(",")
                rate, burst = int(rate), int(burst)
            except ValueError:
                parser.error(f"Invalid workload {value!r}")
            if (not 1 <= rate * args.seconds / 60 < 10000 or burst < 1
                    or len(set(sizes)) != len(sizes) or not set(sizes) <= set(args.sizes)):
                parser.error(f"Invalid workload rate, burst, or configured sizes in {value!r}")
            workloads.append((rate, burst, sizes))
    prompts = json.loads(args.prompts.read_text(encoding="utf-8")) if args.prompts else prompt_set
    if not prompts or not isinstance(prompts, (list, tuple)) or any(not isinstance(p, str) or not p for p in prompts):
        parser.error("The prompt set must be a nonempty array of strings")
    prompts = list(prompts)
    if args.checkpoint == "dmd2" and (args.adapter is None or not args.adapter.is_file()):
        parser.error("DMD2 requires the local adapter")
    args.project, args.snapshot, args.work = (path.resolve() for path in (args.project, args.snapshot, args.work))
    steps = 2 if args.checkpoint == "dmd2" else 8
    weights = "Qwen-Image-2.1" if args.checkpoint == "dmd2" else "Qwen-Image-2.1-Turbo"
    model = "Qwen-Image-2.1-DMD2-2steps-v1.5" if steps == 2 else "Qwen/Qwen-Image-2.1-Turbo"
    for name in (".venv", ".npu24", ".npu24-tune", ".npu-encoder", f"models/{weights}"):
        if not (args.project / name).is_dir():
            parser.error(f"Missing prepared project directory {name}")
    with socket.socket() as check:
        check.bind(("127.0.0.1", args.port))
    args.work.mkdir(mode=0o700)
    copy_service(args.snapshot, args.work, args.checkpoint)
    if runtime_modes:
        install_runtime_probe(args.work)
    for name in (".venv", ".npu24", ".npu24-tune", ".npu-encoder"):
        (args.work / name).symlink_to(args.project / name, target_is_directory=True)
    mode_path = args.work / "pipeline_mode"
    set_mode(mode_path, service_mode or (args.modes[0] if runtime_modes else "serial"))
    control_path = args.work / "control.json"
    control_path.write_text('{"features":["qkv","normgraph"]}', encoding="utf-8")
    devices = [str(args.device_offset + index) for index in range(4)]
    placement = {"text": devices[args.text_rank], "vae": devices[args.vae_rank]}
    deadlines = dict(zip(args.sizes, args.deadline_ms))
    env = {**os.environ, "QWEN21_ABLATION_MODE": str(mode_path), "QWEN21_SP4_EXPERIMENT": str(control_path),
           "QWEN21_ABLATION_DEADLINES": json.dumps(deadlines),
           "QWEN21_MLP_NZ": '["proj"]', "QWEN21_DIT_PARALLEL_SEND": "1", "QWEN21_DIT_OVERLAP_PREFIX": "1"}
    if args.adapter:
        env["QWEN21_DMD2_ADAPTER"] = str(args.adapter.resolve())
    device_state = subprocess.check_output(["npu-smi", "info"], text=True)
    (args.work / "npu-before.txt").write_text(device_state, encoding="utf-8")
    occupied = occupied_devices(device_state, devices)
    if occupied:
        raise RuntimeError(f"Experiment requires idle cards; occupied: {', '.join(occupied)}")
    token = secrets.token_urlsafe(36)
    keys = args.work / "api-key.json"
    keys.touch(mode=0o600)
    keys.write_text(json.dumps({"bench": token}), encoding="utf-8")
    command = [str(args.work / ".venv/bin/python"), "-u", "serve_qwen21_npu.py", "--variant", "turbo",
               "--steps", str(steps), "--port", str(args.port), "--model-dir", str(args.project / "models" / weights),
               "--devices", devices[0], placement["text"], placement["vae"],
               "--dit-peers", *devices[1:], "--dit-share-devices",
               "--dit-mlp-graph", "--dit-resident-schedule", "--pipeline-text", "--pipeline-vae", "--vae-fp16-transfer",
               "--png-compress-level", "3", "--api-key-file", str(keys), "--rate-limit", "600", "--max-pending", "16",
               "--queue-timeout", "12"]
    report = {"model": model, "steps": steps, "devices": devices, "placement": placement, "prompts": prompts, "cfg": 1,
              "sizes": args.sizes, "deadline_ms": deadlines, "seconds": args.seconds, "modes": args.modes,
              "workloads": [{"rate": rate, "burst_size": burst, "sizes": sizes}
                            for rate, burst, sizes in workloads],
              "runs": [], "matched_images": []}
    if args.resume_from:
        previous = json.loads(args.resume_from.read_text(encoding="utf-8"))
        for name in ("model", "steps", "devices", "prompts", "cfg", "sizes", "deadline_ms", "seconds", "modes", "workloads"):
            if previous[name] != report[name]:
                raise ValueError(f"Resume configuration differs for {name}")
        if previous.get("placement", {"text": devices[3], "vae": devices[2]}) != placement:
            raise ValueError("Resume configuration differs for text or VAE placement")
        report["runs"] = [run for run in previous["runs"] if "stage_events" in run]
        report["resumed_from"] = str(args.resume_from)
    completed = {(r["mode"], r["repeat"], r["rate"], r["burst_size"], tuple(r["sizes"]))
                 for r in report["runs"]}
    log_path = args.work / "service.log"
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=args.work, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            wait_ready(args.port, process)
            for size in args.sizes:
                for index, prompt in enumerate(prompts[:4]):
                    warm = request(args.port, token, model, prompt, size, 10 + index)
                    if warm["status"] != "ok":
                        raise RuntimeError(f"Warmup failed for {size}: {warm['status']}")
            if runtime_modes:
                for mode in args.modes:
                    set_mode(mode_path, mode)
                    for size in args.sizes:
                        warm = request(args.port, token, model, prompts[0], size, 19)
                        if warm["status"] != "ok":
                            raise RuntimeError(f"Warmup failed for {mode} at {size}: {warm['status']}")
            for repeat in range(args.repeat):
                modes = args.modes if repeat % 2 == 0 else args.modes[::-1]
                order = workloads if repeat % 2 == 0 else workloads[::-1]
                for workload in order:
                    for mode in modes:
                        rate, burst, sizes = workload
                        if (mode, repeat, rate, burst, tuple(sizes)) in completed:
                            continue
                        set_mode(mode_path, service_mode or mode)
                        run = run_window(args, token, model, mode, workload, repeat, prompts)
                        report["runs"].append(run)
                        save_report(args.work / "result.json", report)
                        add_stage_metrics(run, trace_window(log_path, run["start_ns"], run["end_ns"]))
                        save_report(args.work / "result.json", report)
                        print(mode, workload, repeat, run["outcomes"], run["on_time_per_minute"],
                              run["success_e2e_ms"], run["stage_ms"], flush=True)
            for mode in args.modes if args.capture else ():
                set_mode(mode_path, service_mode or mode)
                folder = args.work / f"images-{mode}"
                folder.mkdir()
                for index in range(args.capture):
                    size = args.sizes[index % len(args.sizes)]
                    prompt = prompts[(index // len(args.sizes)) % len(prompts)]
                    path = folder / f"{index:04}.png"
                    row = request(args.port, token, model, prompt, size, 1000 + index, path)
                    report["matched_images"].append({"index": index, "mode": mode, "size": size, "prompt": prompt,
                                                     "seed": 1000 + index, "file": str(path.relative_to(args.work)), **row})
                    save_report(args.work / "result.json", report)
        finally:
            try:
                os.killpg(process.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
            try:
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    pass
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait(timeout=10)
                state = subprocess.check_output(["npu-smi", "info"], text=True)
                for _ in range(20):
                    if not occupied_devices(state, devices):
                        break
                    time.sleep(1)
                    state = subprocess.check_output(["npu-smi", "info"], text=True)
                (args.work / "npu-after.txt").write_text(state, encoding="utf-8")
                print("Post-run NPU processes on selected cards:", occupied_devices(state, devices), flush=True)
            finally:
                keys.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
