"""Verify the loopback v2 gateway without printing or copying either API key."""

import base64
import io
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image


root = Path(__file__).resolve().parent
host = "http://127.0.0.1:18094"
token = (root.parent / "demo-v1" / "demo-token").read_text().strip()


def get(path):
    with urlopen(host + path, timeout=8) as response:
        return response.read()


def generate(payload, authorized=True):
    headers = {"Content-Type": "application/json"}
    if authorized:
        headers["Authorization"] = "Bearer " + token
    request = Request(host + "/v1/images/generations", data=json.dumps(payload).encode(), headers=headers)
    try:
        with urlopen(request, timeout=95) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        return error.code, json.load(error)


def main():
    page = get("/").decode("utf8")
    assert "四卡出图台" in page and "结构化约束" not in page
    health = json.loads(get("/healthz"))
    assert health["status"] == "ready" and health["devices"] == [4, 5, 6, 7]
    assert generate({"prompt": "茶杯"}, authorized=False)[0] == 401
    assert generate({"prompt": "茶杯", "objects": [{"name": "茶杯", "count": True}]})[0] == 400
    examples = {ex["type"]: ex for ex in json.loads(get("/v1/examples"))}
    assert "两只黄色梨" in examples["count"]["prompt"] and "三个红苹果" in examples["count"]["prompt"]
    assert all(set(ex) == {"name", "type", "prompt", "seed"} for ex in examples.values())
    rows = []
    for kind, route in (("menu", "menu"), ("quadrants", "quadrants"), ("layout", "dmd2_layout"),
                        ("label", "dmd2_label"), ("count", "dmd2_count"), ("exclusion", "dmd2_exclusion")):
        payload = {k: v for k, v in examples[kind].items() if k not in ("name", "type")}
        status, data = generate(payload)
        assert status == 200, (kind, status, data)
        meta = data["meta"]
        assert meta["route"] == route, meta
        with Image.open(io.BytesIO(base64.b64decode(data["data"][0]["b64_json"], validate=True))) as image:
            assert image.size == (1024, 1024) and image.format == "PNG"
            image.load()
        if kind == "label":
            assert meta["checks"]["label_geometry"]["outside_safe_pixels"] == 0
        if kind == "count":
            assert meta["checks"]["instance_count"] == "unchecked"
        if kind == "exclusion":
            assert meta["checks"]["forbidden_absence"] == "unchecked"
        row = {k: meta[k] for k in ("route", "timing_ms", "checks") if k in meta}
        rows.append(row)
        print(route, meta["timing_ms"]["total"], flush=True)
    visible = examples["count"]["prompt"]
    samples = (
        ("model-round-pear-2-apple-3", visible.replace("长方盘", "圆盘"), (2, 3), 2053),
        ("model-round-pear-3-apple-3", visible.replace("长方盘", "圆盘").replace("两只", "三只"), (3, 3), 2053),
        ("model-office", "俯拍胡桃木书桌，左侧放两本蓝色笔记本，右边放三支银色钢笔。商品摄影。", (2, 3), 2053),
    )
    for name, prompt, expected, seed in samples:
        status, data = generate({"prompt": prompt, "seed": seed})
        assert status == 200, (name, status)
        meta = data["meta"]
        items = meta["checks"]["recognized_constraints"]
        assert meta["route"] == "dmd2_count" and meta["model"] and meta["steps"] == 2
        assert tuple(i["count"] for i in items) == expected
        assert [i["position"] for i in items] == ["左侧", "右侧"]
        assert meta["prompt_used"].startswith(prompt.rstrip("。"))
        raw = base64.b64decode(data["data"][0]["b64_json"], validate=True)
        with Image.open(io.BytesIO(raw)) as image:
            assert image.size == (1024, 1024) and image.format == "PNG"
        (root / (name + ".png")).write_bytes(raw)
        print(name, meta["timing_ms"]["total"], flush=True)
    (root / "verification-v2.json").write_text(json.dumps({"health": health, "rows": rows}, indent=2),
                                               encoding="utf8")


if __name__ == "__main__":
    main()
