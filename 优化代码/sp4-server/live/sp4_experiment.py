import time

import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F


features = set()
events = None


def pack_weights(model):
    for block in model.transformer_blocks:
        attn = block.attn
        layers = (attn.to_q, attn.to_k, attn.to_v)
        if any(layer.bias is not None for layer in layers):
            raise RuntimeError("Expected bias-free QKV projections")
        packed = torch.cat([layer.weight.detach() for layer in layers], dim=0)
        attn.register_parameter("_experiment_packed_qkv", torch.nn.Parameter(packed, requires_grad=False))
        for layer in layers:
            layer.weight = None


def restore_weight_views(model):
    for block in model.transformer_blocks:
        attn = block.attn
        layers = (attn.to_q, attn.to_k, attn.to_v)
        packed = attn._experiment_packed_qkv
        for layer, part in zip(layers, packed.chunk(3, dim=0), strict=True):
            layer.weight = torch.nn.Parameter(part, requires_grad=False)


def prepare(qwen, attn, states, rotary, cache, mode, cache_slice):
    if "qkv" not in features:
        return qwen._qwenimage21_prepare_qkv(attn, states, rotary, cache, mode, cache_slice)
    weight = (attn._experiment_nz_qkv if 'nz_qkv' in features and hasattr(attn, '_experiment_nz_qkv') else attn._experiment_packed_qkv)
    q, k, v = (x.unflatten(-1, (attn.heads, -1))
               for x in F.linear(states, weight).chunk(3, dim=-1))
    if 'normgraph' in features and rotary is not None:
        q, k = norm_rope_graph(q, k, attn.norm_q.weight, attn.norm_k.weight, rotary)
    else:
        q, k = attn.norm_q(q).to(v.dtype), attn.norm_k(k).to(v.dtype)
        if rotary is not None:
            q = qwen.apply_rotary_emb_qwen(q, rotary, use_real=False)
            k = qwen.apply_rotary_emb_qwen(k, rotary, use_real=False)
    if mode == "extract":
        cache.store(k[:, cache_slice].clone(), v[:, cache_slice].clone())
    return q, k, v, q.size(1)


def rank_major(q, k, v, prefix, ranks):
    batch, tokens, heads, width = q.shape
    shape = (batch, tokens - prefix, ranks, heads // ranks, width)
    parts = [x[:, prefix:].reshape(shape).permute(2, 0, 1, 3, 4).unsqueeze(1) for x in (q, k, v)]
    return torch.cat(parts, dim=1).contiguous()


def event():
    if events is None:
        return None
    value = torch.npu.Event(enable_timing=True)
    value.record()
    return value


def schedule(model, inputs, img_shapes, timesteps, sigma_deltas, trace_latents=False, trace_phase=False):
    global features, events
    from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVCache

    control = Path(os.environ["QWEN21_SP4_EXPERIMENT"])
    case = json.loads(control.read_text())
    features = set(case["features"])
    rank = torch.distributed.get_rank()
    cache = QwenImage21KVCache(len(model.transformer_blocks)) if "kv" in features else None
    saved = []
    latents = inputs["hidden_states"].float()
    try:
        for index, (timestep, delta) in enumerate(zip(timesteps, sigma_deltas, strict=True)):
            if trace_phase and inputs['hidden_states'].size(1) >= 8192:
                torch.npu.synchronize()
                marker = json.dumps({'phase': f'dit-{index}', 'ns': time.monotonic_ns()})
                os.write(1, ('REQUEST_PHASE ' + marker + '\n').encode())
            if cache is not None:
                inputs.update(kv_cache=cache, kv_cache_mode="extract" if index == 0 else "cached")
            inputs["hidden_states"] = latents.half()
            inputs["timestep"] = timestep.expand(latents.size(0))
            if case.get("profile") and rank == 0 and index == 3:
                events = []
            noise = model(**inputs, img_shapes=img_shapes, return_dict=False)[0]
            latents = latents + delta * noise[:, -latents.size(1):].float()
            if trace_latents or (case.get("trace") and rank == 0):
                saved.append(latents)
            if events is not None:
                torch.npu.synchronize()
                names = ("qkv_norm_rope", "pack_submit", "wait_and_overlap", "projection_to_exchange")
                totals = [sum(row[a].elapsed_time(row[b]) for row in events)
                          for a, b in ((0, 1), (1, 2), (2, 3), (0, 3))]
                path = control.parent / (case["tag"] + "-stages.json")
                path.write_text(json.dumps({"layers": len(events), **dict(zip(names, totals))}))
                events = None
        if case.get("trace") and rank == 0:
            import numpy as np
            np.save(control.parent / (case["tag"] + ".npy"), torch.stack(saved).cpu().numpy())
        return torch.stack(saved) if trace_latents else latents
    finally:
        features = set()
        events = None

norm_rope_graph = None


def fp16_norm_rope(q, k, qw, kw, frequency):
    def apply(value, weight):
        x = value.float()
        normalized = (x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * weight.float()).to(value.dtype)
        real, imaginary = normalized.float().unflatten(-1, (-1, 2)).unbind(-1)
        cosine, sine = frequency.unsqueeze(1).unbind(-1)
        return torch.stack((real * cosine - imaginary * sine, real * sine + imaginary * cosine), -1
                           ).flatten(-2).to(value.dtype)
    return apply(q, qw), apply(k, kw)


def setup_fp16(model):
    global norm_rope_graph
    import torch_npu
    torch.npu.config.allow_internal_format = True
    if os.environ.get("QWEN21_NORM_GRAPH") != "1":
        # TorchAir is not installed on this host; run the same norm+RoPE math eagerly.
        norm_rope_graph = fp16_norm_rope
        print("NORM_ROPE_EAGER torchair_disabled", flush=True)
        return
    import torchair
    norm_rope_graph = torch.compile(
        fp16_norm_rope, backend=torchair.get_npu_backend(), fullgraph=True, dynamic=True)


def prepack_full_mlp(model, device):
    import torch_npu
    torch.npu.config.allow_internal_format = True
    projections = json.loads(os.environ["QWEN21_MLP_NZ"])
    for block in model.transformer_blocks:
        for name in projections:
            linear = getattr(block.img_mlp, name)
            weight = torch_npu.npu_format_cast(linear.weight.detach().to(device), 29)
            linear.weight = torch.nn.Parameter(weight, requires_grad=False)
    torch.npu.empty_cache()
    formats = [torch_npu.get_npu_format(getattr(model.transformer_blocks[0].img_mlp, name).weight)
               for name in projections]
    print(f"MLP_PREPACKED layers={len(model.transformer_blocks)} projects={projections} formats={formats}",
          flush=True)
