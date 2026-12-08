"""Counterfactual replay of measured serial stages. Run in the artifact folder.

The initial error labels and masks are supplied offline. Timing queues are
simulated and quality outcomes come from blind rubric scores of saved images.
"""

import heapq
import itertools
import json
import math
import random
import re
import statistics
from collections import deque
from pathlib import Path


HERE = Path(__file__).resolve().parent
RECORDS = json.loads((HERE / "action-records.json").read_text())
KEY = json.loads((HERE / "blind-key.json").read_text())
RATINGS = json.loads((HERE / "blind-scores.json").read_text())
LIVE = json.loads((HERE / "live-probe.json").read_text())
assert set(RATINGS) == set(KEY)
SCORES = {
    (mapping["case"], mapping["action"]): RATINGS[code]["pass"]
    for code, mapping in KEY.items()
}
ERRORS = [name for name, row in RECORDS.items() if "patch" in row["actions"]]
CLEAN = [name for name in RECORDS if name not in ERRORS]
assert ERRORS and CLEAN and all(SCORES[name, "keep"] for name in CLEAN)
MODES = ("keep", "patch", "retry", "time-only", "quality-time", "queue-aware")
CAPACITY_WINDOW = 2.0


def saturated_spacing_ms():
    gaps = []
    for run in LIVE["rounds"]:
        if run["mode"] != "keep":
            continue
        completions = [row["scheduled_s"] + row["elapsed_s"] for row in run["requests"]]
        gaps.extend((right-left)*1000 for left, right in zip(completions[2:], completions[3:]))
    return statistics.median(gaps)


SATURATED_SPACING_MS = saturated_spacing_ms()


def model_duration(record):
    headers = {key: float(value) for key, value in re.findall(r"([\w-]+);dur=([\d.]+)", record["server_timing"])}
    device = record.get("device_stage_ms", {})
    encoder = device.get("encoder", headers.get("text", 80))
    png = headers.get("png", 260)
    decoder = device.get("decoder", 410)
    dit = device.get("DiT resident schedule", max(1, headers.get("inference", 1500) - decoder))
    extra = max(0, record["http_ms"] - encoder - dit - decoder - png - headers.get("queue", 0))
    # Treat enough decode work as sharing the generation bottleneck to match
    # the observed completion interval without changing serial action latency.
    main_lane = max(dit, min(dit + decoder, SATURATED_SPACING_MS))
    return [(stage, duration / 1000) for stage, duration in
            (("encoder", encoder), ("dit", main_lane), ("vae", dit + decoder - main_lane),
             ("cpu", png), ("http", extra))]


def action_duration(name, action):
    row = RECORDS[name]
    if action == "first":
        return model_duration(row["case"]["initial"])
    if action == "retry":
        return model_duration(row["actions"]["retry"])
    if action == "patch":
        return [("cpu", row["actions"]["patch"]["elapsed_ms"] / 1000)]
    return []


def estimate(name, action):
    kind = RECORDS[name]["case"]["kind"]
    peers = [p for p in ERRORS if p != name and RECORDS[p]["case"]["kind"] == kind]
    peers = peers or [p for p in ERRORS if p != name]
    p = (1 + sum(SCORES[n, action] for n in peers)) / (2 + len(peers))
    estimates = [action_duration(n, action) for n in peers]
    durations = [(stage, statistics.median(item[i][1] for item in estimates))
                 for i, (stage, _) in enumerate(estimates[0])]
    return p, durations


def make_trace(seed, rate, burst, count=48):
    rng = random.Random(seed)
    t = 0.0
    output = []
    for i in range(count):
        if i:
            gap = 60 / rate
            t += gap * ((.24 if i % 6 < 4 else 2.52) if burst else rng.uniform(.76, 1.24))
        population = ERRORS if rng.random() < .25 else CLEAN
        output.append((t, rng.choice(population)))
    return output


def simulate(trace, deadline, policy, probe=None):
    events = []
    seq = itertools.count()
    free = {lane: 0.0 for lane in ("encoder", "dit", "vae", "cpu")}
    recent = deque()
    results = {}

    def push(t, index, phase, stages):
        heapq.heappush(events, (t, next(seq), index, phase, stages))

    def schedule(t, index, phase, stages):
        if not stages:
            push(t, index, phase, ())
            return
        (stage, duration), *rest = stages
        finished = t + duration if stage == "http" else max(t, free[stage]) + duration
        if stage != "http":
            free[stage] = finished
        push(finished, index, phase, rest)

    def choose(t, i, name):
        if name not in ERRORS:
            return "keep"
        if probe is not None:
            return probe[1] if i == probe[0] else "keep"
        if policy in ("keep", "patch", "retry"):
            return policy
        possible = {}
        for action in ("patch", "retry"):
            p, durations = estimate(name, action)
            predicted = t
            for stage, duration in durations:
                predicted = max(predicted, free.get(stage, 0)) + duration
            if predicted > trace[i][0] + deadline:
                continue
            price = 0
            if policy == "queue-aware":
                # Rising lane occupancy and recent input rate predict contention.
                # The scheduler never reads future arrivals in the trace.
                rate = len(recent) / 8
                price = sum(duration * rate * min(1, max(0, free.get(stage, t) - t) / CAPACITY_WINDOW)
                            for stage, duration in durations if stage in ("dit", "cpu"))
            possible[action] = p - price
        if policy == "time-only":
            return next((a for a in ("retry", "patch") if a in possible), "keep")
        if not possible:
            return "keep"
        best = max(possible, key=possible.get)
        return best if possible[best] > 0 else "keep"

    for i, (arrival, _) in enumerate(trace):
        push(arrival, i, "arrival", ())
    while events:
        t, _, i, phase, stages = heapq.heappop(events)
        arrival, name = trace[i]
        while recent and recent[0] < t - 8:
            recent.popleft()
        if phase == "arrival":
            recent.append(t)
            schedule(t, i, "first", action_duration(name, "first"))
        elif stages:
            schedule(t, i, phase, stages)
        elif phase == "first":
            action = choose(t, i, name)
            schedule(t, i, action, action_duration(name, action))
        else:
            results[i] = {"action": phase, "latency_s": t - arrival,
                          "qualified": SCORES[name, phase],
                          "good": t <= arrival + deadline and SCORES[name, phase]}
    return results


def aggregate():
    report = {"settings": {"primary_deadline_s": 4, "deadline_sensitivity": [3, 5],
                           "requests_per_trace": 48, "paired_seeds": 12,
                           "nominal_error_probability": .25,
                           "effective_main_lane_spacing_ms": SATURATED_SPACING_MS,
                           "groups": ["steady-28", "steady-44", "burst-44"]},
              "policy_rows": [], "single_intervention": [], "traces": []}
    first_control = LIVE["rounds"][0]["requests"]
    live_trace = [(row["scheduled_s"], row["case"]) for row in first_control]
    live_checks = []
    for trial in LIVE["rounds"]:
        index = LIVE["target_index"]
        replay = simulate(live_trace, 4, "keep", probe=(index, trial["mode"]))
        lost = [i for i in range(len(first_control)) if i != index and
                first_control[i]["elapsed_s"] <= 4 < trial["requests"][i]["elapsed_s"]]
        live_checks.append({"mode": trial["mode"], "other_responses_displaced": lost,
                            "other_actual_on_time": sum(r["index"] != index and r["elapsed_s"] <= 4
                                                        for r in trial["requests"]),
                            "other_simulated_on_time": sum(i != index and r["latency_s"] <= 4
                                                           for i, r in replay.items()),
                            "other_pixel_matches": sum(r["index"] != index and r["pixels_match_scored_variant"]
                                                       for r in trial["requests"])})
    report["live_latency_check"] = live_checks
    for rate, burst in ((28, False), (44, False), (44, True)):
        label = f'{"burst" if burst else "steady"}-{rate}'
        traces = [make_trace(5400+i, rate, burst) for i in range(12)]
        for i, trace in enumerate(traces):
            report["traces"].append({"group": label, "id": i, "arrivals": trace})
        minutes = sum((trace[-1][0]+60/rate)/60 for trace in traces)
        for deadline in (3, 4, 5):
            for policy in MODES:
                runs = [simulate(t, deadline, policy) for t in traces]
                results = [r for run in runs for r in run.values()]
                counts = [sum(item["good"] for item in run.values()) for run in runs]
                good = sum(counts)
                report["policy_rows"].append({
                    "group": label, "deadline_s": deadline, "policy": policy,
                    "good_per_min": round(good/minutes, 3),
                    "good": good, "requests": len(results), "per_trace_good": counts,
                    "patches": sum(r["action"]=="patch" for r in results),
                    "retries": sum(r["action"]=="retry" for r in results),
                    "late": sum(r["latency_s"]>deadline for r in results)})
        for i, trace in enumerate(traces):
            baseline = simulate(trace, 4, "keep")
            targets = [target for target, (_, case) in enumerate(trace)
                       if 4 <= target < 44 and case in ERRORS]
            for target in targets:
                for action in ("patch", "retry"):
                    modified = simulate(trace, 4, "keep", probe=(target, action))
                    lost = sum(bool(baseline[j]["good"]) and not modified[j]["good"]
                               for j in baseline if j != target)
                    report["single_intervention"].append({
                        "group": label, "trace": i, "index": target, "action": action,
                        "other_good_lost": lost, "target_saved": modified[target]["good"]})
    return report


if __name__ == "__main__":
    (HERE/"replay-results.json").write_text(json.dumps(aggregate(), indent=2), encoding="utf-8")
