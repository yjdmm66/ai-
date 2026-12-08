"""Compare the base and DMD2 models on the same three-card direct path."""

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import torch
from diffusers import FlowMatchEulerDiscreteScheduler, QwenImage21Pipeline
from transformers import Qwen3VLProcessor

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("arm", choices=("base", "dmd2"))
    args = parser.parse_args()
    if args.arm == "base":
        snapshot = args.work / "base-worker"
        if not snapshot.is_dir():
            raise ValueError("Base arm requires an isolated worker with adapter merge disabled")
        sys.path.insert(0, str(snapshot))
    from replay_prompt_preservation_eager import bad_band
    from replay_reference_dmd2 import SIGMAS, aux_worker
    from run_qwen21_hybrid import start_worker

    torch.set_num_threads(8)
    model = args.project / "models/Qwen-Image-2.1"
    cases = json.loads(args.plan.read_text())
    base = args.arm == "base"
    steps, cfg = (40 if base else 2), 1.0
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        model / "scheduler",
        **({} if base else {"use_dynamic_shifting": False, "shift": 1.0, "shift_terminal": None}),
    )
    with start_worker(args.project, model, 4) as dit, \
            aux_worker(args.project, model, 5, "text") as text_encoder, \
            aux_worker(args.project, model, 6, "vae") as vae:
        pipe = QwenImage21Pipeline(
            scheduler=scheduler, vae=vae, text_encoder=text_encoder, transformer=dit,
            processor=Qwen3VLProcessor.from_pretrained(model / "processor", local_files_only=True),
            sample_sigmas=None if base else SIGMAS,
        )
        pipe.set_progress_bar_config(disable=True)
        prepare_latents = pipe.prepare_latents
        latent_hash = None

        def record_latents(*pos, **kw):
            nonlocal latent_hash
            value = prepare_latents(*pos, **kw)
            first = value[0] if isinstance(value, (tuple, list)) else value
            latent_hash = hashlib.sha256(first.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
            return value

        pipe.prepare_latents = record_latents
        cases = [dict(cases[0], id="warm", seed=10)] + cases
        ids = list(range(len(cases)))
        random.Random(1531 if base else 2403).shuffle(ids)
        for case in cases:
            started = time.perf_counter()
            with torch.inference_mode():
                dit.begin_request()
                extra = {} if base else {"sigmas": SIGMAS}
                image = pipe(prompt=case["prompt"], image=None, height=1024, width=1024,
                             output_resolution=1024, num_inference_steps=steps,
                             true_cfg_scale=cfg, use_kv_cache=False,
                             generator=torch.Generator("cpu").manual_seed(case["seed"]), **extra).images[0]
            name = f"{args.arm}-{ids.pop():03d}.png"
            image.save(args.work / name, compress_level=1)
            corrupted = bad_band(image)
            row = {**case, "arm": args.arm, "steps": steps, "cfg": cfg, "image": name,
                   "latent_sha256": latent_hash, "seconds": round(time.perf_counter() - started, 3),
                   "purple_band": bool(corrupted)}
            with (args.work / f"{args.arm}.jsonl").open("a") as result:
                print(json.dumps(row, ensure_ascii=False), file=result)
            print(case["id"], row["seconds"], corrupted, flush=True)
            if corrupted:
                raise RuntimeError("Purple band detected on direct output")


if __name__ == "__main__":
    main()
