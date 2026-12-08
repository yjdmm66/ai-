"""Pair frozen B with a pre-edit carton gate and a separate overlap-rescue arm."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("ledger", "scores", "b_source", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    ledger = json.loads(args.ledger.read_text())
    scores = json.loads(args.scores.read_text())
    if hashlib.sha256(args.b_source.read_bytes()).hexdigest() != ledger["b_sha256"] or (
        scores["b_sha256"] != ledger["b_sha256"]
    ):
        raise ValueError("Frozen B hash mismatch")

    source = args.b_source.read_text().split("\nmodel=CountVerifier", 1)[0]
    cutoff = '    boxes=[r for r in boxes if not any(intersection_over_union(r["box"],b["box"])>.38 for b in rivals)]'
    if source.count(cutoff) != 1:
        raise ValueError("Frozen overlap selection line missing")
    selection = '    pick=boxes[0]["box"]'
    if source.count(selection) != 1:
        raise ValueError("Frozen B chosen box line missing")
    gate = selection + '\n    if tuple(pick) not in approved:\n        return img,"no_confirmed_target",None,None'
    rescue = '    boxes=[r for r in boxes if tuple(r["box"]) in approved]'
    scopes = {}
    variants = {
        "B_replay": source,
        "B_gate": source.replace(selection, gate),
        "crop_rescue": source.replace(cutoff, rescue),
    }
    for arm, variant in variants.items():
        scope = {"__file__": str(args.b_source)}
        exec(compile(variant, str(args.b_source), "exec"), scope)
        scopes[arm] = scope

    class FrozenDetector:
        def __init__(self, proposals):
            self.proposals = proposals

        def detect(self, image, queries):
            return {query: self.proposals.get(query, []) for query in queries}

    counts, records = {}, []
    scored = {row["id"]: row for row in scores["rows"]}
    for row in ledger["rows"]:
        if row["cohort"] not in {"fixed", "fixture", "positive"}:
            continue
        key = row["id"]
        arms = {"B": {"box": row["pick"], "status": row["status"], "pixels": row["changed_pixels"]}}
        if key in scored:
            with Image.open(row["file"]) as image:
                rgb = np.asarray(image.convert("RGB"))
            candidates = scored[key]["candidates"]
            approved = {tuple(r["box"]) for r in candidates if r["confirmed_at_zero_margin"]}
            detector = FrozenDetector(row["candidates"][0])
            for arm, scope in scopes.items():
                scope["approved"] = approved
                scope["spec"][key] = (row["target"], row["confusers"], "only", "blue")
                cv2.setRNGSeed(0)
                out, status, box, _ = scope["b_repair"](rgb, key, detector)
                arms[arm] = {"box": box, "status": status,
                             "pixels": int(np.any(out != rgb, axis=2).sum())}
        else:
            arms.update({arm: arms["B"] for arm in scopes})
        for arm, result in arms.items():
            group = counts.setdefault(arm, {}).setdefault(row["cohort"], Counter())
            if row["cohort"] == "positive":
                group["selected" if result["box"] else "unconfirmed"] += 1
                group["edited"] += bool(result["pixels"])
            else:
                group["false_edit" if result["pixels"] else
                      "wrong_selection_no_edit" if result["box"] else "correct_rejection"] += 1
        records.append({"id": key, "cohort": row["cohort"], "file": row["file"], "arms": arms})
    args.output.write_text(json.dumps({"groups": counts, "rows": records}, indent=2) + "\n")


if __name__ == "__main__":
    main()
