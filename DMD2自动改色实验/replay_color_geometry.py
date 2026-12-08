"""Try a shape-constrained color mask on archived cup inputs."""

import argparse
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from repair_object_details import recolor_instance
from replay_local_finish import read_rgb
from replay_object_repair_cpu import repair_package
from replay_targeted_repairs import cup_region, measure


def infer_cup_color_region(rgb):
    core = cup_region(rgb)
    if core is None:
        return None
    _, top, width, height = cv2.boundingRect(np.uint8(core))
    hue, saturation, value = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    red_green = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 1]
    distance = cv2.distanceTransform(np.uint8(~core), cv2.DIST_L2, 5)
    off_tone = (hue >= 113) & (hue < 177) & (saturation >= 38) & (value >= 35)
    if height <= width:
        allowed = off_tone & (red_green >= 142) & (distance <= 12)
    else:
        # Use the already identified cup walls to constrain extrapolation
        # through the shadowed lower part beside the neighbor cup.
        rows = np.arange(top + round(0.55 * height), top + round(0.91 * height))
        observed = [(row, np.percentile(np.flatnonzero(core[row]), [8, 97]))
                    for row in rows if np.count_nonzero(core[row]) >= 12]
        if len(observed) < 0.75 * len(rows):
            return core
        points = np.array([entry[1] for entry in observed])
        fitted = np.polyfit([entry[0] for entry in observed], points, 1)
        y, x = np.ogrid[:rgb.shape[0], :rgb.shape[1]]
        walls = y * fitted[0] + fitted[1]
        same_cup = (x >= walls[:, 0, None] - 4) & (x <= walls[:, 1, None])
        same_cup &= (y >= top + 0.59 * height) & (y <= top + 1.17 * height)
        # Keep the separate red fruit on the other side of the cup boundary.
        red_objects = ((hue <= 27) | (hue >= 171)) & (saturation >= 90) & (value >= 50)
        red_objects &= (x >= walls[:, 1, None] - 180) & (y >= top + 0.80 * height)
        fruit = cv2.dilate(np.uint8(red_objects), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) != 0
        allowed = off_tone & (red_green >= 134) & (distance <= 0.23 * height) & same_cup & ~fruit
    joined = allowed | core
    _, labels = cv2.connectedComponents(np.uint8(joined))
    return joined & np.isin(labels, np.unique(labels[core]))


def recolor(rgb):
    region = infer_cup_color_region(rgb)
    if region is None:
        return rgb, {"status": "no_confirmed_cup"}
    result, info = recolor_instance(rgb, region, "蓝色")
    outside = int(np.count_nonzero(np.any(result != rgb, axis=2) & ~region))
    if outside:
        raise RuntimeError("Recolor escaped its inferred region")
    return result, {"status": info["status"], "outside_inferred_region": outside}


def quality(source, restored, expected, allowed):
    difference = np.any(source != restored, axis=2)
    total = int(difference.sum())
    return {"coverage": round(float(np.count_nonzero(difference & expected) / expected.sum()), 5),
            "precision": round(float(np.count_nonzero(difference & allowed) / total), 5) if total else None,
            "outside_annotation_pixels": int(np.count_nonzero(difference & ~allowed))}


def compare(out, source, previous, result, expected, allowed):
    crop = (312, 176, 630, 555)
    changed = np.any(source != result, axis=2)
    overlay = np.rint(result * 0.55 + 255 * 0.45).astype(np.uint8)
    overlay[expected & ~changed] = (0, 166, 204)
    overlay[changed & ~allowed] = (250, 93, 23)
    canvas = Image.new("RGB", (1318, 425), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (label, frame) in enumerate(zip(
        ("Original", "Previous mask", "Shape-constrained mask", "Missed: cyan / Added outside: orange"),
        (source, previous, result, overlay),
    )):
        left = 8 + 328 * i
        draw.text((left, 9), label, fill="black")
        canvas.paste(Image.fromarray(frame).crop(crop), (left, 28))
    canvas.save(out, quality=95, subsampling=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    root = Path(__file__).parent
    old = root / "results-2026-12-05-object-repair"
    previous = root / "results-2026-12-05-targeted-repair/cup-local-shape"
    annotations = json.loads((old / "color-region-annotations.json").read_text())
    rows = []
    for seed, polygon in annotations.items():
        name = f"r0-block-07-{seed}.png"
        path = old / "color-inputs" / name
        source = read_rgb(path)
        reference, _ = repair_package(path.read_bytes(), polygon=polygon)
        with Image.open(io.BytesIO(reference)) as frame:
            expected = np.any(np.asarray(frame.convert("RGB")) != source, axis=2)
        allowed = np.zeros(source.shape[:2], dtype=np.uint8)
        cv2.fillPoly(allowed, [np.asarray(polygon, dtype=np.int32)], 1)
        allowed = allowed != 0
        attempts = [measure(path.read_bytes(), recolor, None) for _ in range(3)]
        encoded, info = attempts[0]
        target = args.output / name
        target.write_bytes(encoded if encoded else path.read_bytes())
        candidate = read_rgb(target)
        older = read_rgb(previous / name)
        rows.append({"seed": seed, "before": quality(source, older, expected, allowed),
                     "after": quality(source, candidate, expected, allowed),
                     "ms": [trial["added_ms"] for _, trial in attempts], **info})
        compare(args.output / f"color-{seed}-comparison.jpg", source, older, candidate, expected, allowed)
    controls = []
    for seed in annotations:
        path = root / "results-2026-12-05-duplicate-print/fullsize/r0-result" / f"r0-text-60-{seed}.png"
        original = read_rgb(path)
        candidate, info = recolor(original)
        controls.append({"file": path.name, "changed": int(np.count_nonzero(np.any(original != candidate, axis=2))),
                         **info})
    report = {"scope": "archived development images; annotations used only for evaluation",
              "cases": rows, "controls": controls}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
