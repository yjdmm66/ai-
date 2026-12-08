"""Authenticated, bounded HTTP transport for the local image pipeline."""

import hmac
import json
import math
import os
from itertools import count
from pathlib import Path
from queue import PriorityQueue
from threading import Thread
import re
import socket
import time
import uuid
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import BoundedSemaphore, Event, Lock


MODEL_NAME = "Qwen/Qwen-Image-2.1"
TURBO_MODEL_NAME = 'Qwen-Image-2.1-DMD2-2steps-v1.5'
SIZES = {
    "512x512": (512, 512),
    "1024x1024": (1024, 1024),
    "2048x2048": (2048, 2048),
    "2400x1792": (2400, 1792),
    "1792x2400": (1792, 2400),
    "2528x1696": (2528, 1696),
    "1696x2528": (1696, 2528),
    "2752x1536": (2752, 1536),
    "1536x2752": (1536, 2752),
}
MAX_BODY = 16 * 1024
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9._~-]{32,128}")


@dataclass(frozen=True)
class ImageRequest:
    prompt: str
    width: int
    height: int
    steps: int
    seed: int
    true_cfg_scale: float
    negative_prompt: str | None


def read_keys(path):
    keys = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(keys, dict) or not keys or len(keys) > 100:
        raise ValueError("Expected a JSON object with 1 to 100 client keys")
    if any(
        not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", name)
        or not isinstance(key, str) or not TOKEN_PATTERN.fullmatch(key)
        for name, key in keys.items()
    ) or len(set(keys.values())) != len(keys):
        raise ValueError("Use unique 32–128 character tokens and simple client names")
    return {name: key.encode("ascii") for name, key in keys.items()}


def validate_request(body, default_steps=40, model_name=MODEL_NAME):
    fields = {"model", "prompt", "size", "seed", "response_format", "num_inference_steps",
              "true_cfg_scale", "negative_prompt"}
    if not isinstance(body, dict) or body.keys() - fields:
        raise ValueError("Expected a JSON object containing only supported image generation fields")
    if body.get("model", model_name) != model_name or body.get("response_format", "b64_json") != "b64_json":
        raise ValueError(f"Use model {model_name} and response_format b64_json")
    prompt = body.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 1024:
        raise ValueError("prompt must contain between 1 and 1024 characters")
    prompt.encode("utf-8")
    size = body.get("size", "512x512")
    if not isinstance(size, str) or size not in SIZES:
        raise ValueError("Supported sizes: " + ", ".join(SIZES))
    seed = body.get("seed", 42)
    if type(seed) is not int or not 0 <= seed <= 2**31 - 1:
        raise ValueError("seed must be an integer between 0 and 2147483647")
    steps = body.get("num_inference_steps", default_steps)
    if type(steps) is not int or not 1 <= steps <= 50:
        raise ValueError("num_inference_steps must be an integer between 1 and 50")
    scale = body.get("true_cfg_scale", 1.0)
    if type(scale) not in (int, float) or not 1 <= scale <= 10 or not math.isfinite(scale):
        raise ValueError("true_cfg_scale must be a number between 1 and 10")
    negative = body.get("negative_prompt")
    if negative is not None:
        if not isinstance(negative, str) or len(negative) > 1024:
            raise ValueError("negative_prompt must be a string of at most 1024 characters")
        negative.encode("utf-8")
    if model_name == TURBO_MODEL_NAME and (steps != 2 or scale != 1 or negative is not None):
        raise ValueError("The distilled checkpoint uses 2 steps, CFG 1, and no negative prompt")
    width, height = SIZES[size]
    return ImageRequest(prompt, width, height, steps, seed, float(scale), negative)


class APIError(Exception):
    def __init__(self, status, code, message, retry_after=None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.retry_after = retry_after


def measured_stage(name, request, function, *args):
    start = time.monotonic_ns()
    if name == 'vae' and request.width == 2048:
        marker = json.dumps({'phase': 'vae', 'ns': start, 'seed': request.seed})
        os.write(1, ('REQUEST_PHASE ' + marker + '\n').encode())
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


class ImageServer(ThreadingHTTPServer):
    daemon_threads = False
    request_queue_size = 32

    def __init__(
        self, port, generate, keys, rate_limit, max_pending, queue_timeout,
        default_steps=40, model_name=MODEL_NAME, *, encode=None, prepare=None, decode=None,
    ):
        self.generate = generate
        self.encode = encode
        self.prepare = prepare
        self.decode = decode
        self.keys = keys
        self.rate_limit = rate_limit
        self.queue_timeout = queue_timeout
        self.default_steps = default_steps
        self.model_name = model_name
        self.admit_lock = Lock()
        self.quota_history = {name: deque() for name in keys}
        self.slots = BoundedSemaphore(max_pending + 1)
        self.connections = BoundedSemaphore(32)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="image")
        self.deadline_executor = DeadlineExecutor()
        self.deadlines = json.loads(os.environ["QWEN21_ABLATION_DEADLINES"])
        self.vae_window = None
        self.prefetch_pending = {}
        self.prefetch_dit_active = False
        self.prefetch_decoder = None
        self.preparer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="text") if prepare else None
        self.decoder = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vae") if decode else None
        self.failed = Event()
        super().__init__(("127.0.0.1", port), ImageHandler)

    def process_request(self, request, client_address):
        if not self.connections.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self.connections.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.connections.release()

    def server_close(self):
        super().server_close()
        self.executor.shutdown(cancel_futures=True)
        self.deadline_executor.shutdown()
        if self.decoder is not None:
            self.decoder.shutdown(cancel_futures=True)
        if self.preparer is not None:
            self.preparer.shutdown(cancel_futures=True)

    def authenticate(self, header):
        scheme, _, value = header.partition(" ")
        if scheme.lower() == "bearer" and TOKEN_PATTERN.fullmatch(value):
            token = value.encode("ascii")
            client = None
            for name, key in self.keys.items():
                if hmac.compare_digest(token, key):
                    client = name
            if client is not None:
                return client
        raise APIError(401, "invalid_api_key", "A valid Bearer API key is required")

    def submit(self, client, arguments):
        started = Event()
        prepared = None
        with self.admit_lock:
            submitted = time.monotonic()
            if self.failed.is_set():
                raise APIError(503, "unavailable", "The inference worker requires a restart")
            history = self.quota_history[client]
            while history and submitted - history[0] >= 60:
                history.popleft()
            if len(history) >= self.rate_limit:
                retry = max(1, int(60 - (submitted - history[0])) + 1)
                raise APIError(429, "rate_limit", "Request rate exceeded", retry)
            if not self.slots.acquire(blocking=False):
                raise APIError(429, "queue_full", "The inference queue is full", 5)
            try:
                mode = Path(os.environ['QWEN21_ABLATION_MODE']).read_text().strip()
                if mode in ('text', 'both', 'stagger'):
                    prepared = self.preparer.submit(self.prepare_request, arguments)
                args = (started, submitted, arguments, prepared, mode)
                if mode == 'deadline':
                    deadline = submitted + self.deadlines[f'{arguments.width}x{arguments.height}'] / 1000
                    future = self.deadline_executor.submit(deadline, self.run, *args)
                else:
                    if mode in ('prefetch', 'prefetch_guarded'):
                        self.prefetch_pending[started] = [arguments, mode, None]
                        self.prefetch_next()
                    future = self.executor.submit(self.run, *args)
            except Exception:
                if prepared is not None:
                    prepared.cancel()
                self.slots.release()
                raise
            history.append(submitted)

        try:
            if not started.wait(self.queue_timeout) and future.cancel():
                raise APIError(503, "queue_timeout", "The request expired while waiting for an inference slot", 5)
            output, queued, generation_started, inference, text = future.result()
            if isinstance(output, Future):
                output, inference = output.result()
            png_started = time.monotonic()
            encoded = self.encode(output) if self.encode is not None else output
            completed = time.monotonic()
            return encoded, queued, completed - generation_started, inference, completed - png_started, text
        finally:
            if prepared is not None:
                prepared.cancel()
            if mode in ('prefetch', 'prefetch_guarded'):
                with self.admit_lock:
                    queued = self.prefetch_pending.pop(started, None)
                if queued is not None and queued[2] is not None:
                    queued[2].cancel()
            self.slots.release()

    def prepare_request(self, arguments):
        if self.failed.is_set():
            raise APIError(503, "unavailable", "The inference worker requires a restart")
        started = time.monotonic()
        return measured_stage('text', arguments, self.prepare, arguments), time.monotonic() - started

    def decode_request(self, output, arguments, inference_start, window=None):
        if self.failed.is_set():
            raise APIError(503, "unavailable", "The inference worker requires a restart")
        try:
            if window is not None:
                window['started'] = time.monotonic()
                window['ready'].set()
            image = measured_stage('vae', arguments, self.decode, output, arguments)
            return image, time.monotonic() - inference_start
        except Exception:
            self.failed.set()
            raise

    def prefetch_next(self):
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

    def run(self, started, submitted, arguments, prepared, mode):
        started.set()
        prefetch = mode in ('prefetch', 'prefetch_guarded')
        if prefetch:
            with self.admit_lock:
                _, _, prepared = self.prefetch_pending.pop(started)
        now = time.monotonic()
        if self.failed.is_set():
            raise APIError(503, "unavailable", "The inference worker requires a restart")
        if now - submitted >= self.queue_timeout:
            raise APIError(503, "queue_timeout", "The request expired while waiting for an inference slot", 5)
        try:
            text_seconds = None
            request = arguments
            if prepared is None:
                arguments, text_seconds = self.prepare_request(request)
            else:
                arguments, text_seconds = prepared.result()
            inference_start = time.monotonic()
            if mode == 'stagger' and self.vae_window is not None:
                window, previous = self.vae_window
                if not previous.done() and window['ready'].wait(0.015):
                    now = time.monotonic()
                    deadline = submitted + self.deadlines[f'{request.width}x{request.height}'] / 1000
                    projected = 1.85 if request.width >= 1024 else 0.65
                    lead = 0.080 if window['width'] >= 1024 else 0.030
                    delay = min(window['started'] + lead - now, deadline - now - projected)
                    if delay > 0 and not previous.done():
                        time.sleep(delay)
            if prefetch:
                with self.admit_lock:
                    self.prefetch_dit_active = True
                    self.prefetch_next()
            try:
                output, inference_seconds = measured_stage('dit', request, self.generate, arguments)
            finally:
                if prefetch:
                    with self.admit_lock:
                        self.prefetch_dit_active = False
            if mode == 'stagger':
                window = {'ready': Event(), 'width': request.width}
                output = self.decoder.submit(self.decode_request, output, request, inference_start, window)
                self.vae_window = (window, output)
            elif prefetch or mode in ('vae', 'both', 'deadline'):
                output = self.decoder.submit(self.decode_request, output, request, inference_start)
                if prefetch:
                    with self.admit_lock:
                        self.prefetch_decoder = output
                    output.add_done_callback(self.prefetch_after_decode)
            else:
                output, inference_seconds = self.decode_request(output, request, inference_start)
        except Exception:
            self.failed.set()
            raise
        return output, now - submitted, now, inference_seconds, text_seconds


class ImageHandler(BaseHTTPRequestHandler):
    timeout = 10

    def log_request(self, code="-", size="-"):
        pass

    def reply(self, status, body, request_id=None, headers=None):
        payload = json.dumps(body).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            if request_id:
                self.send_header("X-Request-Id", request_id)
            for header, value in (headers or {}).items():
                self.send_header(header, str(value))
            self.end_headers()
            self.wfile.write(payload)
        except (ConnectionError, socket.timeout):
            pass

    def do_GET(self):
        if self.path != "/healthz":
            self.reply(404, {"error": {"code": "not_found", "message": "Unknown endpoint"}})
        elif self.server.failed.is_set():
            self.reply(503, {"status": "unavailable"})
        else:
            self.reply(200, {"status": "ready", "devices": [4, 5, 6, 7]})

    def read_arguments(self):
        if self.headers.get_content_type() != "application/json" or self.headers.get("Transfer-Encoding"):
            raise APIError(415, "invalid_content_type", "Send JSON with Content-Length")
        try:
            lengths = self.headers.get_all("Content-Length", [])
            if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdecimal():
                raise ValueError("A valid Content-Length is required")
            length = int(lengths[0])
            if length > MAX_BODY:
                raise APIError(413, "request_too_large", "Request body exceeds 16 KiB")
            payload = self.rfile.read(length)
            if len(payload) != length:
                raise ValueError("Incomplete request body")
            return validate_request(
                json.loads(payload.decode("utf-8")), self.server.default_steps, self.server.model_name,
            )
        except TimeoutError as error:
            raise APIError(408, "read_timeout", "Request body read timed out") from error
        except (ValueError, RecursionError) as error:
            raise APIError(400, "invalid_request", "Invalid JSON body" if isinstance(error, RecursionError) else str(error)) from error

    def do_POST(self):
        request_id = uuid.uuid4().hex
        client = None
        details = {}
        headers = {}
        try:
            if self.path != "/v1/images/generations":
                raise APIError(404, "not_found", "Unknown endpoint")
            client = self.server.authenticate(self.headers.get("Authorization", ""))
            arguments = self.read_arguments()
            encoded, queued, generated, inference, png, text = self.server.submit(client, arguments)
            headers["Server-Timing"] = (
                f"queue;dur={queued * 1000:.3f}, inference;dur={inference * 1000:.3f}, png;dur={png * 1000:.3f}"
            )
            details = {
                "queue_seconds": round(queued, 3), "generation_seconds": round(generated, 3),
                "inference_seconds": round(inference, 3), "png_seconds": round(png, 3), "model": self.server.model_name,
                "size": f"{arguments.width}x{arguments.height}", "steps": arguments.steps,
            }
            if text is not None:
                headers["Server-Timing"] += f", text;dur={text * 1000:.3f}"
                details["text_seconds"] = round(text, 3)
            status, body = 200, {"created": int(time.time()), "data": [{"b64_json": encoded}]}
        except APIError as error:
            status, body = error.status, {"error": {"code": error.code, "message": str(error)}}
            if error.retry_after is not None:
                headers["Retry-After"] = error.retry_after
            if status == 401:
                headers["WWW-Authenticate"] = "Bearer"
        except Exception as error:
            import traceback
            traceback.print_exc()
            details = {"exception_type": type(error).__name__}
            status, body = 500, {"error": {"code": "inference_failed", "message": "Image generation failed"}}
        self.reply(status, body, request_id, headers)
        print(json.dumps({"request_id": request_id, "client": client, "status": status, **details}), flush=True)
