"""Four-card gateway with opt-in text, count, and exclusion constraints."""

import argparse
import base64
import io
import json
import time
import unicodedata
from collections import deque
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
from PIL import Image

from demo_api import ConstraintRejected, FONT, Handler, choose, generate, validate
from fruit_arrangement import extract_fruit_counts, render_fruit
from label_layout import locate_label, render_in_label
from scene_constraints import count_guidance, extract_constraints, object_plan


SLOTS = ("左上", "左中", "左下", "右上", "右中", "右下", "中上", "正中", "中下")
FIELDS = {"text_lines", "objects", "exclude", "desired_appearance"}
LABEL = ("这是无字底图。正面设置一块居中、正对镜头、四边清晰的浅米白哑光矩形标签，"
         "约占画面宽度一半。标签内完全留白，画面其他位置也不出现招牌文字、数字或标识。")
PLATTER_PROMPT = ("俯拍米色桌面上的白色长方盘。盘内总共只有八个水果。"
                  "左半部分是五只独立的黄色梨，排列成三行，第一行两只，第二行两只，第三行一只。"
                  "右半部分是三个独立的红苹果，纵向排列成一列，每行一个。"
                  "水果之间留有明显空隙，盘内其余区域保持空白，不摆放任何其他水果。"
                  "所有水果完整可见，互不遮挡，写实摄影。")
PRESETS = (
    ("花店三行招牌", "label", "花店入口挂一块奶油色方形告示牌，逐行写「春枝花房」「手绑花束 68 元」「周三暂停营业」。",
     "奶油色方形告示牌，花店入口", {"text_lines": ["春枝花房", "手绑花束 68 元", "周三暂停营业"]}),
    ("左五梨右三苹果", "count", PLATTER_PROMPT, PLATTER_PROMPT, {}),
    ("纯巧克力蛋糕", "exclusion", "白瓷盘上放一片巧克力慕斯蛋糕，顶部覆盖平整的深棕巧克力釉面，不加草莓、水果或奶油装饰。",
     "商业目录照片，白瓷盘上一片巧克力慕斯蛋糕",
     {"exclude": ["草莓", "水果", "奶油装饰"],
      "desired_appearance": "顶部是一块平整、连贯的纯深棕巧克力釉面，干净的白盘完整可见"}),
)
PRESET_REQUESTS = {visible: {"prompt": scene, **fields} for _, kind, visible, scene, fields in PRESETS
                   if kind != "count"}


def single_line(value, limit):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"内容须为 1–{limit} 个字符")
    if any(unicodedata.category(char) in ("Cc", "Cf", "Cs", "Zl", "Zp") for char in value):
        raise ValueError("内容须为单行文字")
    return value


def validate_objects(groups):
    if not isinstance(groups, list) or not 1 <= len(groups) <= 6:
        raise ValueError("objects 须包含 1–6 组物体")
    all_slots = set()
    clean = []
    total = 0
    for group in groups:
        if not isinstance(group, dict) or not {"name", "count"} <= group.keys() <= {"name", "count", "positions"}:
            raise ValueError("每组物体须提供 name、count，可选 positions")
        name = single_line(group["name"], 32).strip()
        count = group["count"]
        if type(count) is not int or not 1 <= count <= 9:
            raise ValueError("count 须为 1–9 的整数")
        total += count
        if total > len(SLOTS):
            raise ValueError("物体总数最多为 9")
        positions = group.get("positions")
        if "positions" in group:
            if not isinstance(positions, list) or len(positions) != count:
                raise ValueError("positions 长度须等于 count")
            for position in positions:
                if position not in SLOTS or position in all_slots:
                    raise ValueError("positions 须为不重复的九宫格方位")
                all_slots.add(position)
        clean.append((name, count, positions))
    available = iter(slot for slot in SLOTS if slot not in all_slots)
    return [dict(name=name, positions=positions or [next(available) for _ in range(count)])
            for name, count, positions in clean]


def validate_request(body):
    if not isinstance(body, dict):
        raise ValueError("请求须为 JSON 对象")
    args = validate({key: value for key, value in body.items() if key not in FIELDS})
    fields = body.keys() & FIELDS
    if not fields:
        if args[1] == "auto":
            if args[0] == PLATTER_PROMPT:
                return (*args, ("natural_count", extract_constraints(args[0])))
            if groups := extract_fruit_counts(args[0]):
                return (*args, ("fruit", groups))
            if preset := PRESET_REQUESTS.get(args[0]):
                return validate_request({**body, **preset})
            if choose(args[0], "auto")[0] not in ("menu", "quadrants") and (plan := extract_constraints(args[0])):
                return (*args, ("natural_count", plan))
        return (*args, None)
    if args[1] != "auto":
        raise ValueError("结构化约束须与 mode=auto 一起使用")
    if fields in ({"text_lines"}, {"text_lines", "objects"}):
        lines = body["text_lines"]
        if not isinstance(lines, list) or not 2 <= len(lines) <= 6:
            raise ValueError("text_lines 须包含 2–6 行")
        lines = [single_line(line, 36) for line in lines]
        objects = validate_objects(body["objects"]) if "objects" in fields else []
        return (*args, ("label", (lines, objects)))
    if fields == {"objects"}:
        return (*args, ("count", validate_objects(body["objects"])))
    if fields == {"exclude", "desired_appearance"}:
        exclusions = body["exclude"]
        if not isinstance(exclusions, list) or not 1 <= len(exclusions) <= 8:
            raise ValueError("exclude 须包含 1–8 个元素")
        exclusions = [single_line(item, 32).strip() for item in exclusions]
        desired = single_line(body["desired_appearance"], 160).strip()
        normalize = lambda value: unicodedata.normalize("NFKC", value).casefold()
        if any(normalize(item) in normalize(args[0] + " " + desired) for item in exclusions):
            raise ValueError("prompt 和 desired_appearance 请描述希望出现的画面，禁用词放在 exclude")
        return (*args, ("exclusion", (exclusions, desired)))
    raise ValueError("可组合文字与数量约束，排除类须同时提供 exclude 与 desired_appearance")


def position_guidance(groups):
    slots = [f"画面{slot}放一件{group['name']}"
             for group in groups for slot in group["positions"]]
    return "。所有目标完整可见、互不遮挡，逐位置摆放：" + "；".join(slots) + "。"


def render_label(encoded, lines):
    with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as image:
        if image.size != (1024, 1024) or image.format != "PNG":
            raise ValueError("Invalid upstream PNG")
        rgb = np.asarray(image.convert("RGB"))
    image, geometry = render_in_label(rgb, locate_label(rgb), lines, str(FONT))
    if image is None:
        return None, geometry
    with io.BytesIO() as buffer:
        Image.fromarray(image).save(buffer, "PNG", compress_level=1)
        return base64.b64encode(buffer.getvalue()).decode("ascii"), geometry


def generate_image(prompt, mode, seed, constraint, token):
    if constraint is None:
        return generate(prompt, mode, seed, token)
    started = time.perf_counter()
    route, specification = constraint
    checks = {}
    if route == "fruit":
        encoded, placed = render_fruit(specification, seed)
        return {
            "created": int(time.time()), "data": [{"b64_json": encoded}],
            "meta": {
                "route": "fruit", "model": None, "steps": 0, "seed": seed,
                "size": "1024x1024", "prompt_used": prompt,
                "checks": {"placements": placed},
                "timing_ms": {"total": round((time.perf_counter() - started) * 1000, 2)},
            },
        }
    if route == "label":
        lines, objects = specification
        effective = prompt + "。" + LABEL
        if objects:
            effective += position_guidance(objects)
            checks.update(instance_count="unchecked", object_position="unchecked")
    elif route == "count":
        effective = prompt + position_guidance(specification) + "空余位置留白。"
        checks["instance_count"] = "unchecked"
    elif route == "natural_count":
        effective = prompt.rstrip("。") + count_guidance(specification)
        checks["recognized_constraints"] = object_plan(specification)
        if any(item.count is not None for item in specification):
            checks["instance_count"] = "unchecked"
        if any(item.position for item in specification):
            checks["object_position"] = "unchecked"
    else:
        excluded, desired = specification
        effective = prompt + "。" + desired + "。"
        checks.update(excluded=excluded, forbidden_absence="unchecked")
    rewrite_ms = (time.perf_counter() - started) * 1000
    result = generate(effective, "model", seed, token)
    meta = result["meta"]
    meta.update(route="dmd2_" + ("count" if route == "natural_count" else route), checks=checks)
    timing = meta["timing_ms"]
    timing["constraint_rewrite"] = round(rewrite_ms, 2)
    if route == "label":
        post_start = time.perf_counter()
        encoded, geometry = render_label(result["data"][0]["b64_json"], lines)
        timing["label_postprocess"] = round((time.perf_counter() - post_start) * 1000, 2)
        checks.update(label_geometry=geometry, background_text="unchecked")
        if encoded is None:
            timing["total"] = round((time.perf_counter() - started) * 1000, 2)
            raise ConstraintRejected({"error": "标签定位或边界检查未通过", "code": geometry["status"],
                                      "data": [], "meta": meta})
        result["data"][0]["b64_json"] = encoded
    timing["total"] = round((time.perf_counter() - started) * 1000, 2)
    return result


class ConstraintHandler(Handler):
    validate_request = staticmethod(validate_request)
    generate_image = staticmethod(generate_image)
    examples = Handler.examples + [{"name": name, "type": kind, "seed": 48 if visible == PLATTER_PROMPT else 2053, "prompt": visible}
                                   for name, kind, visible, _, _ in PRESETS]


class InternalImageHandler(ConstraintHandler):
    requests = deque()
    rate_lock = Lock()

    def do_GET(self):
        if self.path == "/healthz":
            return super().do_GET()
        return self.send(404, {"error": "接口不存在"})

    def do_POST(self):
        if self.path != "/v1/images/generations":
            return self.send(404, {"error": "接口不存在"})
        with self.rate_lock:
            now = time.monotonic()
            while self.requests and now - self.requests[0] >= 60:
                self.requests.popleft()
            allowed = len(self.requests) < 20
            if allowed:
                self.requests.append(now)
        if not allowed:
            return self.send(429, {"error": "生成请求频率过高，请稍后重试"})
        return super().do_POST()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18094)
    parser.add_argument("--token-file", type=Path)
    parser.add_argument("--internal-api", action="store_true")
    parser.add_argument("--upstream-key-file", type=Path, required=True)
    config = parser.parse_args()
    if not FONT.is_file():
        raise SystemExit("Chinese label font unavailable")
    cv2.setNumThreads(2)
    if not config.internal_api and config.token_file is None:
        parser.error("--token-file is required for the demo")
    if config.internal_api and config.bind != "192.168.0.95":
        parser.error("--internal-api requires the private .95 interface")
    token = config.token_file.read_text(encoding="utf8").strip() if config.token_file else None
    upstream_token = json.loads(config.upstream_key_file.read_text(encoding="utf8"))["local-client"]
    if (not config.internal_api and not token) or not upstream_token:
        raise SystemExit("Missing API key")
    handler = InternalImageHandler if config.internal_api else ConstraintHandler
    with ThreadingHTTPServer((config.bind, config.port), handler) as server:
        server.authorization = None if config.internal_api else f"Bearer {token}".encode()
        server.upstream_token = upstream_token
        print(f"CONSTRAINT_API_READY {config.bind}:{config.port}", flush=True)
        server.serve_forever()
