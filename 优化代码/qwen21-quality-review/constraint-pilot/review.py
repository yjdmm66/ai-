"""Build anonymous review sheets. Outputs contain no model names except the key."""
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from experiment import OMISSION


ROOT = Path(__file__).resolve().parent
OUT = ROOT / os.environ.get("QWEN_REVIEW_DIR", "review")


def entries():
    rows = []
    for d in ("fast", "turbo"):
        source = ROOT / d / "measurements.jsonl"
        if source.exists():
            for line in source.read_text(encoding="utf8").splitlines():
                row = json.loads(line)
                row["image"] = d + "/" + row["file"]
                rows.append(row)
    return rows


def sheet(rows, prefix, font_file):
    cols, cell, caption = 4, 292, 65
    font = ImageFont.truetype(font_file, 16)
    header = ImageFont.truetype(font_file, 19)
    for page, offset in enumerate(range(0, len(rows), 12), 1):
        batch = rows[offset:offset+12]
        output = Image.new("RGB", (cols*cell, ((len(batch)+cols-1)//cols)*(cell+caption)), "#f2f4f9")
        draw = ImageDraw.Draw(output)
        for i, (anonymous, row) in enumerate(batch):
            x, y = i%cols*cell, i//cols*(cell+caption)
            exp = row["expected"]
            clue = " / ".join(exp) if isinstance(exp, list) else exp
            if row["kind"] == "omission":
                subject = OMISSION[int(row["id"][1:3])-1][0]
                clue = "排除 " + clue + " / " + subject
            draw.text((x+6, y+1), anonymous, font=header, fill="#21283e")
            for j, start in enumerate(range(0, min(len(clue), 34), 17)):
                draw.text((x+6, y+24+j*16), clue[start:start+17], font=font, fill="#21283e")
            with Image.open(ROOT / row["image"]) as image:
                thumb = image.convert("RGB").resize((cell-8, cell-8), Image.Resampling.LANCZOS)
            output.paste(thumb, (x+4, y+caption))
        output.save(OUT / f"{prefix}-{page:02}.jpg", quality=93)


def ocr(rows):
    from rapidocr_onnxruntime import RapidOCR
    model = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
    cached = ROOT / "review-fast" / "ocr.json"
    cache = json.loads(cached.read_text(encoding="utf8")) if cached.exists() else {}
    readings = {}
    for anonymous, row in rows:
        if anonymous in cache and row["arm"] != "turbo":
            readings[anonymous] = cache[anonymous]
            continue
        lines, _ = model(str(ROOT / row["image"]))
        readings[anonymous] = [
            {"text": line[1], "confidence": round(float(line[2]), 4)}
            for line in sorted(lines or [], key=lambda line: min(p[1] for p in line[0]))
        ]
    return readings


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    font_file = os.environ["QWEN_PILOT_FONT"]
    by_kind = defaultdict(list)
    source = entries()
    planned = []
    for mode in ("fast", "turbo"):
        planned.extend(json.loads((ROOT / f"{mode}-plan.json").read_text(encoding="utf8")))
    lookup = {(r["id"], r["arm"]): r for r in source if r["status"] == "ok"}
    if arm_filter := os.environ.get("QWEN_REVIEW_ARM"):
        lookup = {pair: row for pair,row in lookup.items() if row["arm"] == arm_filter}
    groups = {"text": "T", "count": "C", "omission": "N", "photo": "P"}
    for kind, prefix in groups.items():
        population = sorted((r["id"], r["arm"]) for r in planned if r["kind"] == kind)
        random.Random(8182 + ord(prefix)).shuffle(population)
        by_kind[kind] = [(f"{prefix}{i:03}", lookup[pair])
                         for i, pair in enumerate(population, 1) if pair in lookup]
        sheet(by_kind[kind], prefix, font_file)
    key = {k: v for rows in by_kind.values() for k, v in rows}
    (OUT / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=2))
    (OUT / "measurements.json").write_text(json.dumps(source, ensure_ascii=False, indent=2))
    if "--ocr" in sys.argv:
        (OUT / "ocr.json").write_text(json.dumps(ocr(by_kind["text"]), ensure_ascii=False, indent=2))
