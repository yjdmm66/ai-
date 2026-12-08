import argparse
import csv
import json
import math
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


def normalize(value):
    value = unicodedata.normalize("NFKC", value).replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", "", value)


def p95(values):
    return sorted(values)[math.ceil(len(values)*0.95)-1]


def replay(groups, judgments, rate, deadline):
    """Serial FIFO sensitivity replay using measured no-queue HTTP as service time."""
    summary = {}
    for arm in ("original", "adapted", "turbo"):
        rows = {r["id"]: (name, r) for name, r in groups[arm] if r["kind"] != "photo"}
        trace = sorted(rows)
        ready = finish = good = pass_late = 0
        spans = []
        for seed in range(12):
            random.Random(4200+seed).shuffle(trace)
            ready = finish = 0
            for step, case in enumerate(trace):
                name, row = rows[case]
                arrived = 60*step/rate
                ready = max(ready, arrived) + row["http_ms"]/1000
                finish = ready + row["post_ms"]/1000
                if judgments.get(name) == "pass":
                    if finish-arrived <= deadline:
                        good += 1
                    else:
                        pass_late += 1
            spans.append(max(finish, 60*len(trace)/rate))
        summary[arm] = dict(good=good, pass_late=pass_late, good_per_min=60*good/sum(spans))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("review", nargs="?", type=Path, default=Path(__file__).parent / "review")
    args = parser.parse_args()
    folder = args.review
    keys = json.loads((folder/"key.json").read_text(encoding="utf8"))
    ocr = json.loads((folder/"ocr.json").read_text(encoding="utf8"))
    stats = defaultdict(list)
    groups = defaultdict(list)
    judgments = {}
    if (folder/"blind-scores.csv").exists():
        with (folder/"blind-scores.csv").open(encoding="utf-8-sig", newline="") as stream:
            judgments = {row["id"]: row["status"] for row in csv.DictReader(stream)}
    for name, row in keys.items():
        groups[row["arm"]].append((name, row))
        stats[(row["arm"], row["kind"])].append((name, row))
    result = {}
    for (arm, kind), rows in stats.items():
        values = [r["end_to_end_ms"] for _, r in rows]
        overlay_ms = [r["post_ms"] for _, r in rows if r["post_ms"]]
        out = dict(n=len(rows), median_ms=median(values), p95_ms=p95(values),
                   within_2s=sum(v <= 2000 for v in values), within_4s=sum(v <= 4000 for v in values),
                   within_6s=sum(v <= 6000 for v in values),
                   blind=dict(Counter(judgments.get(n, "unscored") for n, _ in rows)))
        if overlay_ms:
            out["overlay_ms"] = median(overlay_ms)
        if kind == "text":
            out["ocr_exact_lines"] = sum(
                [normalize(v["text"]) for v in ocr[n]] == [normalize(s) for s in r["expected"]]
                for n,r in rows
            )
        result[arm+"_"+kind] = out
    for arm, group in groups.items():
        rows = [(n,r) for n,r in group if r["kind"] != "photo"]
        elapsed = [r["end_to_end_ms"] for _,r in rows]
        result[arm+"_constraints"] = dict(n=len(rows), median_ms=median(elapsed), p95_ms=p95(elapsed),
                                           within_2s=sum(v <= 2000 for v in elapsed),
                                           within_4s=sum(v <= 4000 for v in elapsed),
                                           blind=dict(Counter(judgments.get(n, "unscored") for n,_ in rows)))
    ready = all(n in judgments for n, r in keys.items() if r["kind"] != "photo")
    pairs = {}
    by_arm = {arm: {r["id"]: (name,r) for name,r in group} for arm,group in groups.items()}
    for comparison in ("adapted", "turbo"):
        if comparison not in by_arm or "original" not in by_arm:
            continue
        base, other = by_arm["original"], by_arm[comparison]
        for kind in ("text", "count", "omission"):
            observed = [case for case in sorted(base.keys() & other.keys())
                        if base[case][1]["kind"] == kind and base[case][0] in judgments and other[case][0] in judgments]
            by_prompt = {}
            for case in observed:
                state = (judgments[base[case][0]] == "pass", judgments[other[case][0]] == "pass")
                by_prompt.setdefault(case.split("-")[0], Counter())[("gain" if state == (False, True) else "loss" if state == (True, False) else "same")] += 1
            pairs[comparison+"_"+kind] = {"n": len(observed), "by_prompt": by_prompt}
    result["paired"] = pairs
    if ready and all(len([r for _, r in groups[a] if r["kind"] != "photo"]) == 90 for a in ("original", "adapted", "turbo")):
        result["serial_fifo_replay"] = {
            f"{rate}rpm_{deadline}s": replay(groups, judgments, rate, deadline)
            for rate in (24, 30) for deadline in (4, 6)
        }
    (folder/"summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
