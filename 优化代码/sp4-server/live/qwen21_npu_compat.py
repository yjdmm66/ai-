"""Scoped real-valued RoPE adaptation for Diffusers Qwen-Image-2.1 on Ascend."""

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace

import torch


def configure_device_api():
    """Expose device discovery used by Diffusers on PyTorch 2.4."""
    import torch_npu  # Registers the NPU device backend.

    if not hasattr(torch, "accelerator"):
        torch.accelerator = SimpleNamespace(
            is_available=torch.npu.is_available,
            current_accelerator=lambda: torch.device("npu"),
        )
    if not hasattr(torch, "get_device_module"):
        torch.get_device_module = lambda device: getattr(torch, torch.device(device).type)


def load_npu_dit_class():
    """Load only the Qwen DiT in an eager-mode PyTorch 2.4 worker."""
    configure_device_api()
    if torch.__version__.split("+")[0] != "2.4.0":
        from diffusers import QwenImage21Transformer2DModel

        return QwenImage21Transformer2DModel

    cuda_op = "_diffusers_flash_attn_3::_flash_attn_forward"
    custom_op = torch.library.custom_op
    register_fake = torch.library.register_fake

    def register_op(name, fn=None, /, **kwargs):
        if name == cuda_op and kwargs.get("device_types") == "cuda":
            return fn if fn is not None else lambda function: function
        return custom_op(name, fn, **kwargs)

    def register_fake_op(name, fn=None, /, **kwargs):
        if name == cuda_op:
            return fn if fn is not None else lambda function: function
        return register_fake(name, fn, **kwargs)

    torch.library.custom_op = register_op
    torch.library.register_fake = register_fake_op
    try:
        import diffusers

        package_name = "diffusers.models.transformers"
        if package_name not in sys.modules:
            # The Transformers package initializer imports unrelated models that need FlexAttention.
            package = ModuleType(package_name)
            package.__path__ = [str(Path(diffusers.__file__).parent / "models" / "transformers")]
            sys.modules[package_name] = package
        model = import_module(f"{package_name}.transformer_qwenimage21")
    finally:
        torch.library.custom_op = custom_op
        torch.library.register_fake = register_fake
    return model.QwenImage21Transformer2DModel


def use_real_rope(transformer):
    """Keep the frequency table on CPU and apply the rotation as real NPU ops."""
    from diffusers.models.transformers import transformer_qwenimage21 as qwen

    original_frequency_lookup = transformer.pos_embed.forward
    original_apply_rotary = qwen.apply_rotary_emb_qwen

    def lookup(img_shapes, image_pad_mask, device):
        frequencies = original_frequency_lookup(img_shapes, image_pad_mask.cpu(), device=torch.device("cpu"))
        return torch.view_as_real(frequencies).to(device)

    def apply_rotary(x, frequencies, use_real=True, use_real_unbind_dim=-1):
        if use_real or frequencies.is_complex():
            return original_apply_rotary(x, frequencies, use_real, use_real_unbind_dim)

        real, imaginary = x.float().unflatten(-1, (-1, 2)).unbind(-1)
        cosine, sine = frequencies.unsqueeze(1).unbind(-1)
        rotated = torch.stack(
            (real * cosine - imaginary * sine, real * sine + imaginary * cosine),
            dim=-1,
        )
        return rotated.flatten(-2).to(x.dtype)

    transformer.pos_embed.forward = lookup
    qwen.apply_rotary_emb_qwen = apply_rotary


def legacy_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, backend=None, parallel_config=None):
    if backend not in (None, "native") or parallel_config is not None:
        raise ValueError("Legacy Ascend DiT uses local native SDPA")
    query, key, value = (tensor.transpose(1, 2) for tensor in (query, key, value))
    sdpa = torch.nn.functional.scaled_dot_product_attention
    # Bound eager attention's score matrix. Each block still attends to every key.
    query_block = max(1, (4096 * 4096) // key.size(-2))
    import sp4_experiment as exp
    if 'split' in exp.features and query.size(-2) == 4096 and key.size(-2) <= 4224:
        query_block = 2048
    if query.size(-2) <= query_block:
        result = sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p)
    else:
        outputs = []
        for start in range(0, query.size(-2), query_block):
            end = start + query_block
            mask = attn_mask
            if mask is not None and mask.ndim >= 2 and mask.size(-2) != 1:
                mask = mask[..., start:end, :]
            outputs.append(sdpa(query[..., start:end, :], key, value, attn_mask=mask, dropout_p=dropout_p))
        result = torch.cat(outputs, dim=-2)
    return result.transpose(1, 2)


def use_legacy_attention(transformer):
    """Use the PyTorch 2.4 SDPA signature and device-independent Q/K norm."""
    from diffusers.models.transformers import transformer_qwenimage21 as qwen

    def portable_norm(norm):
        def forward(states):
            values = states.float()
            scale = (values.square().mean(dim=-1, keepdim=True) + norm.eps).rsqrt()
            return (values * scale * norm.weight.float()).to(states.dtype)

        return forward

    qwen.dispatch_attention_fn = legacy_sdpa
    for block in transformer.transformer_blocks:
        block.attn.norm_q.forward = portable_norm(block.attn.norm_q)
        block.attn.norm_k.forward = portable_norm(block.attn.norm_k)


def probe_transformer():
    transformer_class = load_npu_dit_class()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    model = transformer_class(
        num_layers=1,
        num_attention_heads=2,
        context_in_dim=64,
    ).eval()
    latents = torch.randn(1, 16, 64) * 0.25
    text = torch.randn(1, 8, 64) * 0.25
    timestep = torch.tensor([0.7])
    image_slots = torch.tensor([[False] * 8 + [True] * 4])
    valid_text = torch.tensor([[True] * 7 + [False]])
    img_shapes = [[(1, 4, 4)]]
    use_legacy_attention(model)

    with torch.inference_mode():
        expected = model(latents, text, timestep, img_shapes, image_slots, valid_text).sample
        use_real_rope(model)
        device = torch.device("npu:0")
        model = model.to(device=device, dtype=torch.float16)
        actual = model(
            latents.to(device=device, dtype=torch.float16),
            text.to(device=device, dtype=torch.float16),
            timestep.to(device=device, dtype=torch.float16),
            img_shapes,
            image_slots.to(device),
            valid_text.to(device),
        ).sample
        torch.npu.synchronize(device)
        assert actual.device.type == "npu", actual.device
        torch.testing.assert_close(actual.float().cpu(), expected, atol=0.025, rtol=0.03)
        print(f"NPU DiT block passed on {torch.npu.get_device_name(0)} with output {tuple(actual.shape)}", flush=True)


if __name__ == "__main__":
    probe_transformer()
