"""Compare new boundary and contact-shadow finishes on archived DMD2 images."""

import argparse
import json
import time
from functools import partial
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from occlusion_geometry import occlusion_geometry
from replay_targeted_repairs import ellipse, json_scalar, measure, repair_scissors_and_dish


def nearest_values(rgb, seed, band):
    """Look up the nearest known foreground or background color in the band."""
    _, labels = cv2.distanceTransformWithLabels(
        np.uint8(~seed), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    colors = np.zeros((labels.max() + 1, 3), dtype=np.float32)
    colors[labels[seed]] = rgb[seed]
    return colors[labels[band]]


def finish_band(source, previous, image, changed, subject, radius):
    """Estimate fractional coverage near the cut using separate color samples."""
    kernel = ellipse(radius * 2 + 1)
    near_cut = cv2.dilate(np.uint8(changed), ellipse(9)) != 0
    inside = cv2.distanceTransform(np.uint8(subject), cv2.DIST_L2, 5)
    outside = cv2.distanceTransform(np.uint8(~subject), cv2.DIST_L2, 5)
    band = near_cut & (inside < radius) & (outside < radius)
    if not band.any():
        return image, 0, 0

    # Close small cutout gaps and remove narrow projections. Apply this prior
    # only along edits so naturally sharp, untouched details remain intact.
    matte = cv2.morphologyEx(np.uint8(subject), cv2.MORPH_CLOSE, kernel)
    matte = cv2.morphologyEx(matte, cv2.MORPH_OPEN, ellipse(5))
    signed = cv2.distanceTransform(matte, cv2.DIST_L2, 5)
    signed -= cv2.distanceTransform(1 - matte, cv2.DIST_L2, 5)
    signed = cv2.GaussianBlur(signed, (0, 0), 1.8)
    alpha = np.clip((signed + 1.35) / 2.7, 0, 1)

    fg_seed = (inside >= 3.0) & (matte != 0)
    saturation = cv2.cvtColor(previous, cv2.COLOR_RGB2HSV)[..., 1]
    bg_seed = (outside >= 3.0) & (saturation <= 30)
    if not fg_seed.any() or not bg_seed.any():
        return image, 0, 0
    fg_color = nearest_values(previous, fg_seed, band)
    bg_color = nearest_values(previous, bg_seed, band)
    candidate_colored = image[band].astype(np.float32)
    source_colored = source[band].astype(np.float32)

    # When the original color agrees with the retained object, reuse its
    # texture. Otherwise extrapolate texture from the surviving side.
    from_original = np.linalg.norm(source_colored - fg_color, axis=1) < 18
    fg_color[from_original] = source_colored[from_original]
    # Apply the change in coverage to already antialiased pixels.
    old_alpha = np.clip((inside[band] - outside[band] + 1.35) / 2.7, 0, 1)
    delta = alpha[band] - old_alpha
    add = np.clip((delta - 0.075) / np.maximum(1 - old_alpha, 0.4), 0, 0.93)
    remove = np.clip((-delta - 0.075) / np.maximum(old_alpha, 0.4), 0, 0.93)
    mixed = candidate_colored + add[:, None] * (fg_color - candidate_colored)
    mixed += remove[:, None] * (bg_color - candidate_colored)
    mixed = np.uint8(np.rint(mixed))
    result = image.copy()
    result[band] = mixed
    amended = np.any(mixed != image[band], axis=1)
    return result, int(amended.sum()), int(np.count_nonzero(amended & from_original & (add > 0)))


def finish_cup_apple(source, previous):
    """Repair residual ownership seams using the original and the saved candidate."""
    before_hsv = cv2.cvtColor(previous, cv2.COLOR_RGB2HSV)
    hue, sat, value = cv2.split(before_hsv)
    changed = np.max(np.abs(source.astype(np.int16) - previous.astype(np.int16)), axis=2) >= 6
    if not changed.any():
        return previous, {"status": "no_prior_edit", "changed_outside_band": 0}

    output = previous
    totals = {}
    for name, rect, radius in (
        ("cup", (0, 120, 620, 755), 6),
        ("apple", (450, 360, 1024, 795), 7),
    ):
        left, top, right, bottom = rect
        crop = np.s_[top:bottom, left:right]
        h, s, v = hue[crop], sat[crop], value[crop]
        selected = (h >= 89) & (h <= 162) if name == "cup" else (h <= 27) | (h >= 166)
        selected &= (s > 55) & (v > 33)
        revised, modified, restored = finish_band(
            source[crop], previous[crop], output[crop], changed[crop], selected, radius
        )
        if modified:
            if output is previous:
                output = previous.copy()
            output[crop] = revised
        totals[name] = {"modified_pixels": modified, "original_color_reused": restored}

    _, _, detected = occlusion_geometry(output)
    counts = [detected["cups_detected"], detected["apples_detected"]]
    if counts != [3, 3]:
        return previous, {"status": "count_verification_declined", "after_detector": counts}
    changed_pixels = np.any(output != previous, axis=2)
    edited_neighborhood = cv2.dilate(np.uint8(changed), ellipse(9)) != 0
    return output, {
        "status": "boundary_candidate",
        "after_detector": counts,
        "changed_pixels": int(changed_pixels.sum()),
        "changed_outside_band": int(np.count_nonzero(changed_pixels & ~edited_neighborhood)),
        "bands": totals,
    }


def read_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def compare(work, name, source, previous, candidate, crops):
    width, height = 1052, 576
    sheet = Image.new("RGB", (width, height), "#f3f6f8")
    draw = ImageDraw.Draw(sheet)
    font_path = Path("C:/Windows/Fonts/segoeui.ttf")
    font = ImageFont.truetype(str(font_path), 18) if font_path.is_file() else ImageFont.load_default()
    images = [Image.fromarray(rgb) for rgb in (source, previous, candidate)]
    for index, (label, image) in enumerate(zip(("DMD2 input", "Previous result", "New experiment"), images)):
        x = 12 + index * 347
        draw.text((x, 10), label, fill="#17283b", font=font)
        sheet.paste(image.resize((334, 334), Image.Resampling.LANCZOS), (x, 38))
    for index, image in enumerate(images[1:]):
        x = 12 + index * 522
        draw.text((x, 385), ("Previous detail", "New detail")[index], fill="#17283b", font=font)
        for crop in crops:
            detail = image.crop(crop)
            sheet.paste(detail, (x, 411))
            x += detail.width + 8
    sheet.save(work / (name + "-comparison.jpg"), quality=95, subsampling=0)


def evaluate_cup(data, original_path):
    previous = read_rgb(original_path)
    return finish_cup_apple(data, previous)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    root = Path(__file__).parent
    old = root / "results-2026-12-05-targeted-repair"
    input_cups = root / "results-2026-12-05-object-repair/color-inputs"
    cups = old / "cup-overlap-geometry-soft-edges"
    prior_scissors = old / "scissors-dish-blade-edge/r0-047.png"
    scissors = root / "results-2026-12-05-prompt-preservation/eager/r0-047.png"
    cases = [
        ("cup-7083", input_cups / "r0-block-07-7083.png", cups / "r0-block-07-7083.png", 3589.0, 329.25,
         ((260, 265, 508, 418), (510, 498, 750, 633))),
        ("cup-8129", input_cups / "r0-block-07-8129.png", cups / "r0-block-07-8129.png", 3588.0, 376.97,
         ((278, 206, 526, 359), (565, 476, 805, 618))),
        ("scissors", scissors, prior_scissors, 3883.5, None,
         ((175, 442, 423, 595), (188, 658, 436, 807))),
    ]
    reports = []
    for name, source, prior, history_ms, prior_ms, crops in cases:
        raw = source.read_bytes()
        previous = read_rgb(prior)
        if prior_ms is None:
            action = partial(repair_scissors_and_dish, refine_contact_shadow=True)
        else:
            action = partial(evaluate_cup, original_path=prior)
        attempts = [measure(raw, action, 0.5 * history_ms - (prior_ms or 0)) for _ in range(3)]
        encoded, info = attempts[0]
        samples = [row["added_ms"] for _, row in attempts]
        output_path = args.output / (name + ".png")
        if encoded is not None:
            output_path.write_bytes(encoded)
            candidate = read_rgb(output_path)
        else:
            candidate = read_rgb(source)
        compare(args.output, name, read_rgb(source), previous, candidate, crops)
        row = {"case": name, "historical_baseline_ms": history_ms,
               "historical_prior_repair_ms": prior_ms, "new_replay_samples_ms": samples,
               "estimated_peak_ratio": round(1 + (max(samples) + (prior_ms or 0)) / history_ms, 4),
               "candidate_diff_from_previous": int(np.count_nonzero(np.any(candidate != previous, axis=2))),
               **info}
        reports.append(row)
        print(json.dumps(row, default=json_scalar), flush=True)
    controls = []
    unchanged_cups = read_rgb(cups / "r0-block-07-8129.png")
    result, info = finish_cup_apple(unchanged_cups, unchanged_cups)
    controls.append({"case": "cup-8129-no-pending-edit", "status": info["status"],
                     "changed_pixels": int(np.count_nonzero(np.any(result != unchanged_cups, axis=2)))})
    for file in ("r0-011.png", "r0-034.png"):
        source = read_rgb(scissors.with_name(file))
        result, info = repair_scissors_and_dish(source, refine_contact_shadow=True)
        controls.append({"case": file, "status": info["status"],
                         "changed_pixels": int(np.count_nonzero(np.any(result != source, axis=2)))})
    summary = {"scope": "Windows CPU archive replay with historical timing references",
               "cases": reports, "unchanged_controls": controls}
    (args.output / "report.json").write_text(
        json.dumps(summary, indent=2, default=json_scalar) + "\n", encoding="utf-8"
    )
    if any(row["changed_pixels"] for row in controls):
        raise RuntimeError("A no-action control was modified")


if __name__ == "__main__":
    main()
