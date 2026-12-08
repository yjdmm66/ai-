"""Apply both text compositors to the exact same generated blank PNGs."""

import argparse
import json
import os
import re
import shutil
import unicodedata
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rapidocr_onnxruntime import RapidOCR

from experiment import overlay
from label_layout import locate_label, render_in_label


def normalize(text):
    text = unicodedata.normalize("NFKC", text).replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", "", text)


def read_text(reader, path, expected):
    lines, _ = reader(str(path))
    strings = [d[1] for d in sorted(lines or [], key=lambda d: min(p[1] for p in d[0]))]
    return strings, [normalize(s) for s in strings] == [normalize(s) for s in expected]


def compose(out, row, root, font_file):
    case = row["id"]
    original = root / "raw" / row["file"]
    fixed = out / f"{case}-fixed.png"
    dynamic = out / f"{case}-dynamic.png"
    shutil.copyfile(original, fixed)
    fixed_ms = overlay(fixed, row["expected"])
    start = perf_counter()
    with Image.open(original) as image:
        rgb = np.asarray(image.convert("RGB"))
    label = locate_label(rgb)
    image, geometry = render_in_label(rgb, label, row["expected"], font_file)
    if image is not None:
        Image.fromarray(image).save(dynamic, compress_level=1)
    else:
        dynamic = None
    return original, fixed, dynamic, dict(row, fixed_ms=fixed_ms, dynamic_ms=(perf_counter()-start)*1000,
                                          geometry=geometry)


def contact_sheets(reviews, out, font_path):
    title = ImageFont.truetype(font_path, 26)
    label = ImageFont.truetype(font_path, 20)
    small = ImageFont.truetype(font_path, 16)
    dim = 325
    row_height = 382
    for start in range(0, len(reviews), 3):
        batch = reviews[start:start+3]
        sheet = Image.new("RGB", (1060, 89 + row_height*len(batch)), "#eef2f7")
        pen = ImageDraw.Draw(sheet)
        pen.text((22, 14), "多行中文贴字｜同一张底图对照", font=title, fill="#1c2f4b")
        for col, header in enumerate(("DMD2 无字底图", "固定区域贴字", "先定位再贴字")):
            pen.text((22 + col*347, 55), header, font=label, fill="#1c2f4b")
        for line, (orig, fixed, dynamic, row) in enumerate(batch):
            y = 90 + row_height*line
            pen.text((22, y), row["id"] + "  " + " / ".join(row["expected"]), font=small, fill="#1c2f4b")
            for col, path in enumerate((orig, fixed, dynamic)):
                x = 22 + col*347
                if path is None:
                    pen.rectangle((x, y+27, x+dim, y+27+dim), fill="#dce5ec")
                    pen.text((x+14, y+41), "定位未通过，未贴字", font=label, fill="#804429")
                    continue
                with Image.open(path) as image:
                    thumb = image.convert("RGB").resize((dim, dim), Image.Resampling.LANCZOS)
                    sheet.paste(thumb, (x, y+27))
                if col == 2:
                    note = f"标签外像素改变数 {row['geometry']['outside_safe_pixels']}"
                    pen.text((x, y+356), note, font=small, fill="#24644c")
        sheet.save(out / f"comparison-{start//3 + 1:02}.jpg", quality=95)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-ocr", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    out = args.output or (root / ("preview" if args.skip_ocr else "results"))
    out.mkdir(exist_ok=True)
    font_file = os.environ["QWEN_PILOT_FONT"]
    source = root / "raw" / "measurements.jsonl"
    samples = [json.loads(line) for line in source.read_text(encoding="utf8").splitlines()]
    reviews = []
    cv2.setNumThreads(2)
    reader = None if args.skip_ocr else RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
    for row in sorted(samples, key=lambda r: r["id"]):
        if row["status"] != "ok":
            continue
        parts = compose(out, row, root, font_file)
        original, fixed, dynamic, trial = parts
        if reader is not None:
            for mode, path in (("fixed", fixed), ("dynamic", dynamic)):
                guess, exact = read_text(reader, path, row["expected"]) if path else ([], False)
                trial[mode + "_ocr"] = guess
                trial[mode + "_ocr_exact"] = exact
        reviews.append(parts)
        print(trial["id"], trial["geometry"]["status"], round(trial["dynamic_ms"]), flush=True)
    contact_sheets(reviews, out, font_file)
    (out / "measurements.json").write_text(json.dumps([r[-1] for r in reviews], ensure_ascii=False, indent=2),
                                           encoding="utf8")


if __name__ == "__main__":
    main()
