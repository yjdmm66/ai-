import json
import os

import torch
from safetensors import safe_open


@torch.no_grad()
def merge_adapter(model):
    torch.set_num_threads(4)
    rank = 32
    targets = ('to_q', 'to_k', 'to_v', 'to_out.0')
    modules = {f'transformer_blocks.{i}.attn.{name}': block.attn.get_submodule(name)
               for i, block in enumerate(model.transformer_blocks) for name in targets}
    with safe_open(os.environ['QWEN21_DMD2_ADAPTER'], framework='pt', device='cpu') as source:
        meta = json.loads(source.metadata()['lora_adapter_metadata'])
        if (meta['transformer.r'] != rank or meta['transformer.lora_alpha'] != rank
                or meta['transformer.rank_pattern'] or meta['transformer.alpha_pattern']):
            raise ValueError('Unexpected LoRA rank or scaling for the DMD2 checkpoint')
        expected = {f'transformer.{name}.lora.{side}.weight'
                    for name in modules for side in ('up', 'down')}
        if set(source.keys()) != expected:
            raise ValueError('Unexpected LoRA target modules for the DMD2 checkpoint')
        for name, module in modules.items():
            key = f'transformer.{name}.lora'
            up = source.get_tensor(f'{key}.up.weight').float()
            down = source.get_tensor(f'{key}.down.weight').float()
            weight = module.weight
            if up.shape != (weight.size(0), rank) or down.shape != (rank, weight.size(1)):
                raise ValueError(f'Wrong LoRA shape for {name}')
            weight.copy_(torch.addmm(weight.float(), up, down))
    print(f'DMD2 merged {len(modules)} projections', flush=True)
