"""Summarize blinded checklist scores after joining the execution key."""

import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path


def summarize(folder):
    plan = {x["id"]:x for x in json.loads((folder/"coverage-plan.json").read_text(encoding="utf-8-sig"))}
    rows = json.loads((folder/"eager/flat.json").read_text(encoding="utf8"))
    judgments = json.loads((folder/"blind-scores.json").read_text(encoding="utf8"))
    arms = defaultdict(list)
    for row in rows:
        scores = judgments[row["id"]]
        if len(scores) != len(plan[row["case"]]["requirements"]) or not set(scores) <= {"pass","fail","uncertain"}:
            raise ValueError(f"Invalid score length or state {row['id']}")
        row["scores"] = scores
        row["passed"] = all(s=="pass" for s in scores)
        arms[row["arm"]].append(row)
    report = {}
    for arm, values in arms.items():
        times = sorted(r["ms"] for r in values)
        cases = defaultdict(list)
        for row in values:
            cases[row["case"]].append(row["passed"])
        report[arm] = dict(images=len(values), all_pass=sum(r["passed"] for r in values),
                           checks=dict(Counter(s for r in values for s in r["scores"])),
                           both_seeds_pass=sum(len(v)==2 and all(v) for v in cases.values()))
        if times:
            report[arm].update(p50_ms=statistics.median(times),p95_ms=times[math.ceil(.95*len(times))-1],
                               correct_within_4s=sum(r["passed"] and r["ms"]<=4000 for r in values))
    paired = defaultdict(dict)
    for row in rows:
        paired[(row["case"],row["seed"])][row["arm"]] = row["passed"]
    report["both_failed"] = [{"case":case,"seed":seed} for (case,seed), arms in sorted(paired.items())
                             if len(arms)==2 and not any(arms.values())]
    report["paired_changes"] = dict(Counter(
        ("both_pass" if by_arm["current"] and by_arm["preserved"] else
         "both_failed" if not by_arm["current"] and not by_arm["preserved"] else
         "preserved_only" if by_arm["preserved"] else "current_only")
        for by_arm in paired.values() if set(by_arm)=={"current","preserved"}))
    (folder/"summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    return report


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])),ensure_ascii=False,indent=2))
