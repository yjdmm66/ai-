"""Loopback-only demonstration gateway for the four-card DMD2 worker."""

import base64
import binascii
import hmac
import io
import json
import os
import re
import socket
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import BoundedSemaphore
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from qwen21_structured_render import render_menu, render_quadrants


ROOT = Path(__file__).resolve().parent
MODEL = "Qwen-Image-2.1-DMD2-2steps-v1.5"
UPSTREAM = os.environ.get("QWEN21_UPSTREAM", "http://127.0.0.1:18281").rstrip("/")
FONT = Path(os.environ.get("QWEN21_LABEL_FONT") or
            Path.home() / "qwen-image21/.sp4-lightning.OE00n7/NotoSansCJKsc-Regular.otf")
POSITIONS = ("左上", "右上", "左下", "右下")
SHAPES = {"正方形": "square", "圆形": "circle", "三角形": "triangle", "五角星": "star"}
COLORS = {"红色": "#db1c1c", "蓝色": "#1263df", "绿色": "#119c2a", "黄色": "#f4c914"}
MENU = "白底咖啡菜单设计，左对齐排四行大号中文黑体，内容严格是「今日特价」「拿铁 18 元」「美式 12 元」「营业 08:30–18:00」。除这四行外无其他文字和图案。"
QUADS = "白底四宫格教学图，无文字及格线。左上一个红色正方形，右上一个蓝色圆形，左下一个绿色三角形，右下一个黄色五角星。每格仅该形状。"
EXAMPLES = {
    "茶馆海报": ("layout", "一张清晰的春季茶馆海报，顶部居中写「春日茶事」，下方写「一壶清香」。木桌上是浅青色陶瓷茶壶、两只杯子和几片绿茶叶，柔和窗光，背景自然留白。", 43),
    "水果摆盘": ("layout", "俯拍一只白色圆盘，盘中正好三个红苹果和两个绿梨，摆开不要遮挡，白底摄影。画面里只有盘子以及这五个水果，无文字。", 47),
    "蓝杯白瓶": ("layout", "一张产品图，左边并排摆正好两只蓝色有把手杯子，右边一只白花瓶，浅灰色背景。整体只有这三件物品和它们的阴影，无文字。", 48),
    "咖啡菜单": ("menu", MENU, 46),
    "四色四宫格": ("quadrants", QUADS, 49),
}
LAYOUTS = {
    "茶馆海报": "一张清晰的春季茶馆海报，顶部居中写「春日茶事」，下方写「一壶清香」。木桌中央放一只浅青色陶瓷茶壶，桌面左边放一只小茶杯，右边放一只小茶杯。左右两只杯子全部清晰入镜，总共两只。桌面前方有几片绿茶叶，柔和窗光，背景留白。",
    "水果摆盘": "正上方俯拍一只白色圆盘，白色背景。盘里五个水果分上下两排，顶部一排从左到右摆三个红苹果，底部一排从左到右摆两个绿梨。三个红苹果和两个绿梨各自分开、均完整可见。画面只有这只盘和盘里的五个水果，无文字。",
    "蓝杯白瓶": "浅灰色背景的产品摄影，桌面一字排开共三件器皿。左侧第一件和第二件都 是蓝色带把手的杯子。右侧第三件是纯白陶瓷细颈空瓶，瓶口朝向镜头，瓶内完全空着。只有这三件器皿及其阴影，背景干净，无文字。".replace("都 是", "都是"),
}
SLOTS = BoundedSemaphore(12)
TIMING = re.compile(r"([a-z_-]+);dur=([0-9.]+)")
SHAPE_PATTERN = re.compile(r"(左上|右上|左下|右下)一个(红色|蓝色|绿色|黄色)(正方形|圆形|三角形|五角星)")


def menu_lines(prompt):
    match = re.fullmatch(r"白底(?:咖啡)?菜单(?:设计)?，左对齐排(?:[一二三四五六]行)?(?:大号中文黑体，)?(?:内容严格是)?((?:「[^「」\r\n]{1,36}」){1,6})。除这[一二三四五六]行外无其他文字和图案。", prompt)
    if match:
        lines = re.findall(r"「([^」]+)」", match[1])
        counts = re.findall(r"([一二三四五六])行", prompt[: match.start(1)] + prompt[match.end(1):])
        if counts and all("一二三四五六".index(count) + 1 == len(lines) for count in counts):
            return lines
    return None


def quadrants(prompt):
    match = re.fullmatch(r"白底四宫格(?:教学图)?，无文字及格线。([^。]+)。每格仅该形状。", prompt)
    if not match:
        return None
    parts = match[1].split("，")
    items = {}
    for part in parts:
        cell = SHAPE_PATTERN.fullmatch(part)
        if not cell or cell[1] in items:
            return None
        items[cell[1]] = (SHAPES[cell[3]], COLORS[cell[2]])
    if len(items) == 4:
        return [items[position] for position in POSITIONS]
    return None


def choose(prompt, mode):
    if mode == "model":
        return "dmd2", prompt, None
    lines = menu_lines(prompt)
    if lines:
        return "menu", prompt, lines
    shapes = quadrants(prompt)
    if shapes:
        return "quadrants", prompt, shapes
    for name, (kind, original, _) in EXAMPLES.items():
        if kind == "layout" and prompt == original:
            return "dmd2_layout", LAYOUTS[name], None
    return "dmd2", prompt, None


def validate(body):
    if not isinstance(body, dict) or body.keys() - {"prompt", "seed", "size", "mode"}:
        raise ValueError("请求只支持 prompt、seed、size、mode")
    prompt = body.get("prompt")
    seed = body.get("seed", 42)
    mode = body.get("mode", "auto")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 1024:
        raise ValueError("prompt 必须为 1–1024 字符")
    prompt.encode("utf-8")
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("seed 必须为 0–2147483647 的整数")
    if body.get("size", "1024x1024") != "1024x1024" or mode not in ("auto", "model"):
        raise ValueError("size 仅支持 1024x1024，mode 仅支持 auto 或 model")
    return prompt.strip(), mode, seed


def generate(prompt, mode, seed, upstream_token):
    started = time.perf_counter()
    route, effective, data = choose(prompt, mode)
    timing = {"routing": round((time.perf_counter() - started) * 1000, 2)}
    if route in ("menu", "quadrants"):
        start_render = time.perf_counter()
        try:
            image = render_menu(data, FONT) if route == "menu" else render_quadrants(data)
        except ValueError:
            route, effective = "dmd2", prompt
        else:
            timing["render"] = round((time.perf_counter() - start_render) * 1000, 2)
            start_png = time.perf_counter()
            with io.BytesIO() as buffer:
                image.save(buffer, "PNG", compress_level=3)
                encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
            timing["png"] = round((time.perf_counter() - start_png) * 1000, 2)
    if route.startswith("dmd2"):
        request = Request(
            f"{UPSTREAM}/v1/images/generations",
            data=json.dumps({"prompt": effective, "seed": seed, "size": "1024x1024"}).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {upstream_token}"},
        )
        with urlopen(request, timeout=90) as response:
            timing.update({key: float(value) for key, value in TIMING.findall(response.headers.get("Server-Timing", ""))})
            encoded = json.load(response)["data"][0]["b64_json"]
    timing["total"] = round((time.perf_counter() - started) * 1000, 2)
    return {"created": int(time.time()), "data": [{"b64_json": encoded}],
            "meta": {"route": route, "model": MODEL if route.startswith("dmd2") else None,
                     "steps": 2 if route.startswith("dmd2") else 0, "seed": seed,
                     "size": "1024x1024", "prompt_used": effective, "timing_ms": timing}}


class Handler(BaseHTTPRequestHandler):
    validate_request = staticmethod(validate)
    generate_image = staticmethod(generate)
    examples = [{"name": name, "prompt": prompt, "seed": seed, "type": kind}
                for name, (kind, prompt, seed) in EXAMPLES.items()]

    def setup(self):
        super().setup()
        self.connection.settimeout(95)

    def send(self, status, payload, content_type="application/json; charset=utf-8"):
        body = payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self.send(200, (ROOT / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/v1/examples":
            self.send(200, self.examples)
        elif self.path == "/healthz":
            try:
                with urlopen(f"{UPSTREAM}/healthz", timeout=2) as response:
                    upstream = json.load(response)
            except (OSError, ValueError):
                upstream = {}
            devices = upstream.get("devices")
            ready = upstream.get("status") == "ready"
            self.send(200 if ready else 503, {
                "status": "ready" if ready else "unavailable",
                "model": MODEL,
                "devices": devices if isinstance(devices, list) else [],
            })
        else:
            self.send(404, {"error": "接口不存在"})

    def do_POST(self):
        if self.path != "/v1/images/generations":
            return self.send(404, {"error": "接口不存在"})
        supplied = self.headers.get("Authorization", "").encode("utf-8")
        if self.server.authorization is not None and not hmac.compare_digest(supplied, self.server.authorization):
            return self.send(401, {"error": "请填写有效的 API 密钥"})
        if self.headers.get_content_type() != "application/json" or self.headers.get("Transfer-Encoding"):
            return self.send(415, {"error": "请提交带 Content-Length 的 JSON"})
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdecimal() or len(lengths[0]) > 6:
            return self.send(400, {"error": "Content-Length 无效"})
        length = int(lengths[0])
        if not 1 <= length <= 16384:
            return self.send(413, {"error": "请求体须在 16 KiB 内"})
        try:
            args = self.validate_request(json.loads(self.rfile.read(length).decode("utf-8")))
        except (ValueError, RecursionError) as error:
            return self.send(400, {"error": str(error)})
        except TimeoutError:
            return self.send(408, {"error": "读取请求超时"})
        if not SLOTS.acquire(blocking=False):
            return self.send(429, {"error": "当前请求过多"})
        try:
            try:
                result = self.generate_image(*args, self.server.upstream_token)
            except ConstraintRejected as error:
                return self.send(422, error.result)
            except HTTPError as error:
                if error.code in (429, 503):
                    return self.send(error.code, {"error": "模型正在处理其他请求，请稍后重试"})
                return self.send(502, {"error": "模型未能生成图片"})
            except (URLError, TimeoutError, socket.timeout):
                return self.send(503, {"error": "模型尚未就绪或请求超时"})
            except (OSError, ValueError, KeyError, binascii.Error):
                return self.send(502, {"error": "出图失败，请检查服务日志"})
            self.send(200, result)
        finally:
            SLOTS.release()


class ConstraintRejected(Exception):
    def __init__(self, result):
        self.result = result
        super().__init__(result["error"])


if __name__ == "__main__":
    demo_token = (ROOT / "demo-token").read_text().strip()
    upstream_token = json.loads((ROOT.parent / "api-key.json").read_text())["local-client"]
    with ThreadingHTTPServer(("127.0.0.1", 18093), Handler) as server:
        server.authorization = f"Bearer {demo_token}".encode()
        server.upstream_token = upstream_token
        print("DEMO_READY 127.0.0.1:18093", flush=True)
        server.serve_forever()
