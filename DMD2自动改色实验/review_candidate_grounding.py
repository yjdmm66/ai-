"""Re-ground carton proposals within their crop using the cached detector."""

import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

from PIL import Image
from count_verifier_crop import CountVerifier
from review_candidate_crops import crop_box


def main():
    ledger_path, weights, output = map(Path, sys.argv[1:])
    ledger = json.loads(ledger_path.read_text())
    model = CountVerifier(weights, 4, image_size=384)
    target = "three dimensional cardboard packaging box"
    rivals = ["flat tabletop sign", "notebook", "flat printed poster", "table or shelf support"]
    result = []
    for row in ledger["rows"]:
        if row["target"] != "carton" or row["cohort"] not in {"fixed", "fixture", "positive"}:
            continue
        path = Path(row["file"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Frozen original mismatch for {row['id']}")
        with Image.open(path) as image:
            rgb = image.convert("RGB")
        scores = []
        for proposal in row["candidates"][0].get("carton", []):
            if proposal["score"] < .42:
                continue
            crop = rgb.crop(crop_box(proposal["box"], rgb.size, .12))
            start = perf_counter()
            detections = model.detect(crop, [target, *rivals])
            strengths = {query: max((hit["score"] for hit in hits
                                      if hit["box"][0] <= .5 <= hit["box"][2]
                                      and hit["box"][1] <= .5 <= hit["box"][3]), default=0)
                         for query, hits in detections.items()}
            margin = strengths[target] - max(strengths[key] for key in rivals)
            scores.append({**proposal, "scores": strengths, "margin": margin,
                           "confirmed_at_zero_margin": strengths[target] >= .42 and margin > 0,
                           "verification_ms": (perf_counter() - start) * 1000})
        result.append({"id": row["id"], "candidates": scores})
        output.write_text(json.dumps({"b_sha256": ledger["b_sha256"], "rows": result}, indent=2))
        print(row["id"], len(scores), flush=True)


if __name__ == "__main__":
    main()
