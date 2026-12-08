"""Verify three-card pairing and prepare anonymous, unmodified PNGs for review."""

import argparse
import json
import random
import shutil
import statistics
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    arms = {}
    for name in ("base", "dmd2"):
        rows = [json.loads(line) for line in (args.run / f"{name}.jsonl").read_text(encoding="utf8").splitlines()]
        arms[name] = {(r["id"], r["seed"]): r for r in rows if r["id"] != "warm"}
    base, dmd2 = arms["base"], arms["dmd2"]
    plan = json.loads((args.run / "plan.json").read_text(encoding="utf8"))
    expected = {(r["id"], r["seed"]) for r in plan}
    if base.keys() != expected or dmd2.keys() != expected:
        raise ValueError("Incomplete pairing")
    for key, row in base.items():
        other = dmd2[key]
        if (row["prompt"] != other["prompt"] or not row["latent_sha256"] or
            row["latent_sha256"] != other["latent_sha256"] or row["purple_band"] or other["purple_band"]):
            raise ValueError(f"Invalid comparison for {key}")

    blind = args.run / "blind"
    blind.mkdir(exist_ok=False)
    shuffled = [row for group in arms.values() for row in group.values()]
    random.Random(33301).shuffle(shuffled)
    key, review = {}, []
    for i, row in enumerate(shuffled, 1):
        name = f"{i:03d}.png"
        shutil.copyfile(args.run / row["image"], blind / name)
        key[name] = {k: row[k] for k in ("arm", "id", "seed", "image")}
        review.append({"image": name, "prompt": row["prompt"], "criteria": [
            {"requirement": requirement, "verdict": None} for requirement in row["checklist"]
        ]})
    for path, payload in ((blind / "checklist.json", review), (args.run / "blind-key.json", key)):
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(json.dumps({"matched_latent_pairs": len(expected), "median_seconds": {
        name: statistics.median(row["seconds"] for row in group.values()) for name, group in arms.items()
    }}))


if __name__ == "__main__":
    main()
