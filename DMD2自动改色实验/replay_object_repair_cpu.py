"""Measure image decoding, object repair, verification and encoding on stored DMD2 outputs."""

import argparse
import base64
import io
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from repair_object_details import recolor_instance, repair_round_count


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def repair_package(raw, *, count=None, polygon=None):
    start = time.perf_counter()
    with Image.open(io.BytesIO(raw)) as image:
        rgb = np.asarray(image.convert("RGB"))
    if count is not None:
        output, info = repair_round_count(rgb, count)
    else:
        region = np.zeros(rgb.shape[:2], dtype=np.uint8)
        cv2.fillPoly(region, [np.asarray(polygon, dtype=np.int32)], 255)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        mask = (region != 0) & (hsv[..., 0] >= 112) & (hsv[..., 1] >= 38)
        output, info = recolor_instance(rgb, mask, "蓝色")
        if np.any(np.any(rgb != output, axis=2) & ~mask):
            raise RuntimeError("Recoloring changed pixels outside the supplied verification mask")
    encoded = None
    if info["status"] in {"repaired", "recolored"}:
        with io.BytesIO() as buffer:
            Image.fromarray(output).save(buffer, "PNG", compress_level=1)
            encoded = buffer.getvalue()
            base64.b64encode(encoded)
    return encoded, {**info, "added_ms": round((time.perf_counter() - start) * 1000, 2)}


def write_result(work, path, baseline_ms, attempts, category, **fields):
    png, result = attempts[0]
    if png:
        (work / path.name).write_bytes(png)
    durations = [info["added_ms"] for _, info in attempts]
    return {"file": path.name, "category": category, "baseline_ms": baseline_ms, **fields, **result,
            "added_samples_ms": durations, "peak_overhead_ratio": round(max(durations) / baseline_ms, 5)}


def reference_cases(project, eager, annotations, work):
    archive = project / ".dmd2-ref-pilot-20261204" / "r0-result"
    baseline = {row["id"]+"-"+str(row["seed"]): row["seconds"] * 1000 for row in load(archive / "results.json")}
    rows = []
    for row in load(eager / "prompt-pairs-0.json"):
        if row["case"] != "single-02":
            continue
        capture = row["arms"]["current"]
        path = eager / capture["image"]
        raw = path.read_bytes()
        attempts = [repair_package(raw, count=6) for _ in range(3)]
        rows.append(write_result(work, path, capture["generation_and_render_ms"], attempts,
                                 "coin-count", seed=row["seed"]))
    for seed, polygon in load(annotations).items():
        path = archive / f"r0-block-07-{seed}.png"
        raw = path.read_bytes()
        attempts = [repair_package(raw, polygon=polygon) for _ in range(3)]
        rows.append(write_result(work, path, baseline[f"block-07-{seed}"], attempts,
                                 "cup-color", seed=int(seed), region_source="human-verified"))
    return rows


def archived_count_cases(archive, work):
    rows = []
    round_classes = {"cylinder", "tomato", "ping pong ball"}
    for row in load(archive / "holdout-count-rows.json"):
        if row["family"] != "single" or row["targets"][0]["query"] not in round_classes:
            continue
        expected = row["targets"][0]["count"]
        capture = row["first"]
        path = archive / capture["image"]
        result = repair_package(path.read_bytes(), count=expected)
        rows.append(write_result(work, path, capture["latency_ms"], [result], "archived-count",
                                 case=row["case"], seed=row["seed"], expected=expected))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path)
    parser.add_argument("--eager", type=Path)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--count-archive", type=Path)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    args.work.mkdir()
    if args.count_archive:
        report = archived_count_cases(args.count_archive, args.work)
    else:
        report = reference_cases(args.project, args.eager, args.annotations, args.work)
    (args.work / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for row in report:
        print(row["file"], row["status"], row["added_samples_ms"], row["peak_overhead_ratio"])


if __name__ == "__main__":
    main()
