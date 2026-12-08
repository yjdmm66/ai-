"""Score frozen B candidate crops with a separate, locally cached CLIP model."""

import argparse
import hashlib
import io
import json
from math import ceil, floor
from pathlib import Path
from time import perf_counter


LABELS = {
    "carton": ("a three-dimensional retail carton made of folded paperboard",
               "a three-dimensional cardboard product packaging box"),
    "sign": ("a flat tabletop sign on a stand", "a flat printed display board"),
    "notebook": ("a closed notebook with bound pages",),
    "poster": ("a flat printed poster or sheet of paper",),
    "furniture": ("the edge or support of a table or shelf",),
    "other": ("background or an unidentifiable fragment of an object",),
}


def crop_box(box, size, padding):
    width, height = size
    x0, y0, x1, y1 = box
    dx, dy = (x1 - x0) * padding, (y1 - y0) * padding
    return (max(0, floor((x0 - dx) * width)), max(0, floor((y0 - dy) * height)),
            min(width, ceil((x1 + dx) * width)), min(height, ceil((y1 + dy) * height)))


def square_crop(image, bounds, background):
    from PIL import Image

    crop = image.crop(bounds)
    side = max(crop.size)
    canvas = Image.new("RGB", (side, side), background)
    canvas.paste(crop, ((side - crop.width) // 2, (side - crop.height) // 2))
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("image_root", type=Path)
    parser.add_argument("clip_model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    ledger = json.loads(args.ledger.read_text(encoding="utf-8"))
    processor = CLIPProcessor.from_pretrained(args.clip_model, local_files_only=True)
    model = CLIPModel.from_pretrained(args.clip_model, local_files_only=True).eval()
    background = tuple(round(255 * value) for value in processor.image_processor.image_mean)
    labels = [(kind, text) for kind, texts in LABELS.items() for text in texts]
    text_inputs = processor(text=[text for _, text in labels], return_tensors="pt", padding=True)
    result = []
    for row in ledger["rows"]:
        if row["target"] != "carton":
            continue
        proposals = row["candidates"][0].get("carton", []) if row["candidates"] else []
        if proposals:
            image_bytes = (args.image_root / row["file"]).read_bytes()
            if hashlib.sha256(image_bytes).hexdigest() != row["sha256"]:
                raise ValueError(f"Frozen input hash mismatch for {row['id']}")
            with Image.open(io.BytesIO(image_bytes)) as source:
                rgb = source.convert("RGB")
        scores = []
        for proposal in proposals:
            box = proposal["box"]
            crops = [square_crop(rgb, crop_box(box, rgb.size, padding), background)
                     for padding in (0, 0.12)]
            started = perf_counter()
            inputs = processor(images=crops, return_tensors="pt")
            with torch.inference_mode():
                logits = model(**text_inputs, **inputs).logits_per_image.tolist()
            by_view = [
                {kind: max(value for (label, _), value in zip(labels, values) if kind == label)
                 for kind in LABELS}
                for values in logits
            ]
            margins = [view["carton"] - max(score for kind, score in view.items() if kind != "carton")
                       for view in by_view]
            scores.append({**proposal, "view_scores": by_view, "min_margin": min(margins),
                           "confirmed_at_zero_margin": min(margins) > 0,
                           "verification_ms": round((perf_counter() - started) * 1000, 2)})
        b_pick = next((candidate for candidate in scores if candidate["box"] == row["pick"]), None)
        if row["pick"] is not None and b_pick is None:
            raise ValueError(f"Frozen B selection missing from proposals for {row['id']}")
        result.append({"id": row["id"], "cohort": row["cohort"], "b_pick": row["pick"],
                       "b_pick_confirmed": b_pick["confirmed_at_zero_margin"] if b_pick else None,
                       "b_changed_pixels": row["changed_pixels"], "candidates": scores})
    args.output.write_text(json.dumps({"b_sha256": ledger["b_sha256"], "rows": result},
                                      ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
