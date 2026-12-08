"""Run the frozen pure-text comparison with the .95 paired benchmark harness."""
import json
import random
import time
from pathlib import Path

import replay_prompt_preservation as previous
import benchmark_qwen21_sp4_stage_ablation as bench
from coverage_pair import plan


def window(args, token, model, mode, workload, repeat, prompts):
    from PIL import Image, ImageDraw
    cases = plan()
    jobs = [(case, seed, arm) for case in cases for seed in case["seeds"] for arm in ("current", "preserved")]
    random.Random(951220).shuffle(jobs)
    results = []
    start = time.monotonic_ns()
    for index, (case, seed, arm) in enumerate(jobs, 1):
        prompt = case["preserved"]
        if arm == "current":
            original = case["original"]
            _, _, _, constraint = previous.validate_request({"prompt": original, "mode": "auto"})
            prompt = original
            if constraint and constraint[0] == "natural":
                prompt, _, _ = previous.prepare_natural_prompt(original, constraint[1])
        name = f"R{index:03}"
        target = args.work / (name + ".png")
        row = bench.request(args.port, token, model, prompt, "1024x1024", seed, target)
        row.update(id=name, case=case["id"], arm=arm, seed=seed, effective=prompt, image=target.name)
        results.append(row)
        bench.save_report(args.work/"coverage-measurements.json", results)
        print(name, row["status"], flush=True)
    for start_image in range(0,len(results),8):
        sheet = Image.new("RGB", (1200, 680), "white")
        draw = ImageDraw.Draw(sheet)
        for index, row in enumerate(results[start_image:start_image+8]):
            x, y = index%4*300,index//4*340
            draw.text((x+4,y+4), row["id"]+" / "+row["case"], fill="black")
            if (args.work/row["image"]).exists():
                with Image.open(args.work/row["image"]) as image:
                    sheet.paste(image.convert("RGB").resize((300,300),Image.Resampling.LANCZOS),(x,y+25))
        sheet.save(args.work/f"blind-{start_image//8+1:02}.jpg",quality=92)
    successes = sum(row["status"]=="ok" for row in results)
    return dict(repeat=repeat, mode=mode, rate=1, burst_size=1, sizes=["1024x1024"], rows=results,
                start_ns=start,end_ns=time.monotonic_ns(),outcomes={"ok":successes,"failed":len(results)-successes},
                on_time_per_minute=None,success_e2e_ms=None)


if __name__ == "__main__":
    bench.main(modes=("prompt_preservation",), service_mode="vae", run_window=window,
               prompt_set=[plan()[0]["original"]])
