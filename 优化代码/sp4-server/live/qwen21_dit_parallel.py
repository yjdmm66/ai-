"""HCCL sequence parallelism for the Qwen-Image-2.1 DiT on one Ascend host."""

import os

import torch
import torch.distributed as dist
import sp4_experiment as exp


def local_sequence(tensor, dim, prefix, start, length):
    size = tensor.size(dim)
    target = tensor.narrow(dim, min(start, size), min(length, max(0, size - start)))
    missing = length - target.size(dim)
    if missing:
        shape = list(target.shape)
        shape[dim] = missing
        target = torch.cat((target, target.new_zeros(shape)), dim=dim)
    return torch.cat((tensor.narrow(dim, 0, prefix), target), dim=dim)


class SequenceAttention:
    def __init__(self, qwen, rank, ranks, head_chunks=1, overlap_prefix=False, overlap_return=False, split_query_return=False):
        self.qwen = qwen
        self.rank = rank
        self.ranks = ranks
        self.head_chunks = head_chunks
        self.overlap_prefix = overlap_prefix
        self.overlap_return = overlap_return
        self.split_query_return = split_query_return

    def target_attention(self, query, key, value, prefix, mask, prefix_work=None, return_work=None, cached=None, stages=None):
        batch, tokens, heads, head_dim = query[:, prefix:].shape
        local_heads = heads // self.ranks
        direct = self.head_chunks == 1 and 'layout' in exp.features
        if not direct:
            qkv = torch.stack((query[:, prefix:], key[:, prefix:], value[:, prefix:]))
            qkv = qkv.reshape(3, batch, tokens, self.ranks, local_heads, head_dim)
            qkv = qkv.permute(3, 0, 1, 2, 4, 5)

        def exchange(packed, asynchronous=False):
            received = torch.empty_like(packed)
            work = dist.all_to_all_single(received, packed, async_op=asynchronous)
            return received, work

        def unpack(received, head_offset):
            chunk_heads = received.size(-2)
            q, k, v = received.permute(1, 2, 0, 3, 4, 5).reshape(
                3, batch, self.ranks * tokens, chunk_heads, head_dim,
            ).unbind(0)
            if prefix or cached is not None:
                start = self.rank * local_heads + head_offset
                head_slice = slice(start, start + chunk_heads)
                prefix_k, prefix_v = cached if cached is not None else (key[:, :prefix], value[:, :prefix])
                k = torch.cat((prefix_k[:, :, head_slice], k), dim=1)
                v = torch.cat((prefix_v[:, :, head_slice], v), dim=1)
            return q, k, v

        def compute(q, k, v, query_tokens):
            attended = self.qwen.dispatch_attention_fn(q, k, v, attn_mask=mask)
            attended = attended.reshape(batch, self.ranks, query_tokens, q.size(2), head_dim)
            return attended.permute(1, 0, 2, 3, 4).contiguous()

        if self.head_chunks == 1:
            packed = exp.rank_major(query, key, value, prefix, self.ranks) if direct else qkv.contiguous()
            received, work = exchange(packed, asynchronous=prefix_work is not None)
            if stages is not None:
                stages.append(exp.event())
            if work is not None:
                prefix_work()
                work.wait()
            if stages is not None:
                stages.append(exp.event())
                exp.events.append(stages)
            q, k, v = unpack(received, 0)
            if self.split_query_return and tokens >= 2 and self.ranks * tokens >= 8192:
                # Each wave includes the same number of query rows for each destination.
                grouped = q.reshape(batch, self.ranks, tokens, local_heads, head_dim)
                waves = grouped.split((tokens + 1) // 2, dim=2)
                sent_outputs = []
                transfers = []
                try:
                    for wave in waves:
                        wave_tokens = wave.size(2)
                        queries = wave.reshape(batch, self.ranks * wave_tokens, local_heads, head_dim)
                        sent_outputs.append(compute(queries, k, v, wave_tokens))
                        transfers.append(exchange(sent_outputs[-1], asynchronous=True))
                finally:
                    for _, work in transfers:
                        work.wait()
                local = torch.cat([output for output, _ in transfers], dim=2)
                return local.permute(1, 2, 0, 3, 4).reshape(batch, tokens, heads, head_dim)
            packed_output = compute(q, k, v, tokens)
            local, work = exchange(packed_output, asynchronous=return_work is not None)
            if work is not None:
                try:
                    return_work()
                finally:
                    work.wait()
            return local.permute(1, 2, 0, 3, 4).reshape(batch, tokens, heads, head_dim)

        slices = [chunk.contiguous() for chunk in qkv.split(local_heads // self.head_chunks, dim=-2)]
        transfers = [exchange(chunk, asynchronous=True) for chunk in slices]
        returned = []
        output_buffers = []
        head_offset = 0
        # HCCL queues input chunks on its communication stream. Only the current chunk gates SDPA.
        for received, work in transfers:
            work.wait()
            output_buffers.append(compute(*unpack(received, head_offset), tokens))
            returned.append(exchange(output_buffers[-1], asynchronous=True))
            head_offset += received.size(-2)
        local_chunks = []
        for received, work in returned:
            work.wait()
            local_chunks.append(received.permute(1, 2, 0, 3, 4))
        return torch.cat(local_chunks, dim=3).reshape(batch, tokens, heads, head_dim)

    def __call__(
        self, attention, hidden_states, attention_mask=None, rotary_emb=None,
        layer_cache=None, kv_cache_mode=None, cache_write_slice=None, segments=None, key_valid=None,
    ):
        stages = [exp.event()] if exp.events is not None else None
        if kv_cache_mode == "cached":
            query, key, value, _ = exp.prepare(self.qwen, attention, hidden_states, rotary_emb, None, None, None)
            if stages is not None:
                stages.append(exp.event())
            local = self.target_attention(query, key, value, 0, attention_mask,
                                          cached=layer_cache.get(), stages=stages)
            return attention.to_out[1](attention.to_out[0](local.flatten(2, 3)))
        if attention_mask is not None:
            raise ValueError("Unsupported prefill mask in the SP4 experiment")
        query, key, value, _ = exp.prepare(self.qwen, attention, hidden_states, rotary_emb,
                                          layer_cache, kv_cache_mode, cache_write_slice)
        if stages is not None:
            stages.append(exp.event())
        prefix = segments[-1][1] if segments else 0
        attend = self.qwen.dispatch_attention_fn

        prefix_outputs = []
        def compute_prefix():
            for start, end, is_text in segments or ():
                mask = None
                if is_text:
                    q_positions = torch.arange(start, end, device=query.device)
                    k_positions = torch.arange(end, device=query.device)
                    mask = (q_positions[:, None] >= k_positions)[None, None]
                if key_valid is not None:
                    valid = key_valid[:, None, None, :end]
                    mask = valid if mask is None else mask & valid
                prefix_outputs.append(attend(
                    query[:, start:end], key[:, :end], value[:, :end], attn_mask=mask,
                ))

        overlap_prefix = self.overlap_prefix and bool(segments)
        if not overlap_prefix:
            compute_prefix()

        def project(states):
            return attention.to_out[1](attention.to_out[0](states.flatten(2, 3)))

        projected_prefix = None

        def project_prefix():
            nonlocal projected_prefix
            projected_prefix = project(torch.cat(prefix_outputs, dim=1))

        target_mask = None if key_valid is None else key_valid[:, None, None]
        local = self.target_attention(
            query, key, value, prefix, target_mask,
            prefix_work=compute_prefix if overlap_prefix else None,
            return_work=project_prefix if self.overlap_return and segments else None, stages=stages,
        )
        if projected_prefix is not None:
            return torch.cat((projected_prefix, project(local)), dim=1)
        return project(torch.cat((*prefix_outputs, local), dim=1))


class SequenceBlock(torch.nn.Module):
    def __init__(self, block, rank, ranks, first, last):
        super().__init__()
        self.block = block
        self.rank = rank
        self.ranks = ranks
        self.first = first
        self.last = last

    @property
    def attn(self):
        return self.block.attn

    def forward(self, hidden_states, **options):
        segments = options.get("segments")
        prefix = segments[-1][1] if segments else 0
        rotary = options.get("rotary_emb")
        mask = options.get("target_token_mask")
        # The parent passes metadata for the full sequence to every block.
        count = (rotary.size(0) if rotary is not None else mask.numel()) - prefix
        local_count = (count + self.ranks - 1) // self.ranks
        padded_count = local_count * self.ranks
        start = prefix + self.rank * local_count
        segment = (prefix, start, local_count)
        if self.first:
            hidden_states = local_sequence(hidden_states, 1, *segment)
        if rotary is not None:
            options["rotary_emb"] = local_sequence(rotary, 0, *segment)
        if mask is not None:
            options["target_token_mask"] = local_sequence(mask, 0, *segment)
        if padded_count != count:
            batch = hidden_states.size(0)
            valid = options.get("key_valid")
            if valid is None:
                valid = torch.ones((batch, prefix + count), dtype=torch.bool, device=hidden_states.device)
            options["key_valid"] = torch.cat((valid, valid.new_zeros((batch, padded_count - count))), dim=1)

        local = self.block(hidden_states, **options)
        if not self.last:
            return local
        batch, _, width = local.shape
        target = local[:, prefix:].contiguous()
        received = target.new_empty((batch * self.ranks, local_count, width))
        dist.all_gather_into_tensor(received, target)
        target = received.reshape(self.ranks, batch, local_count, width)
        target = target.transpose(0, 1).reshape(batch, padded_count, width)[:, :count]
        return torch.cat((local[:, :prefix], target), dim=1)


def enable_sequence_parallel(transformer, rank, ranks):
    from diffusers.models.transformers import transformer_qwenimage21 as qwen

    blocks = transformer.transformer_blocks
    head_chunks = int(os.environ.get("QWEN21_DIT_HEAD_CHUNKS", "1"))
    overlap_prefix = os.environ.get("QWEN21_DIT_OVERLAP_PREFIX") == "1"
    overlap_return = os.environ.get("QWEN21_DIT_OVERLAP_RETURN") == "1"
    split_query_return = os.environ.get("QWEN21_DIT_SPLIT_QUERY_RETURN") == "1"
    if head_chunks < 1:
        raise ValueError("QWEN21_DIT_HEAD_CHUNKS must be positive")
    if (overlap_prefix or overlap_return or split_query_return) and head_chunks != 1:
        raise ValueError("Attention overlap requires one head chunk")
    if overlap_return and split_query_return:
        raise ValueError("Query wave return and prefix projection overlap must be evaluated separately")
    for index, block in enumerate(blocks):
        if block.attn.heads % ranks:
            raise ValueError("DiT attention heads must divide evenly across ranks")
        if (block.attn.heads // ranks) % head_chunks:
            raise ValueError("Attention heads per rank must divide evenly into QWEN21_DIT_HEAD_CHUNKS")
        block.attn.set_processor(SequenceAttention(
            qwen, rank, ranks, head_chunks, overlap_prefix, overlap_return, split_query_return,
        ))
        blocks[index] = SequenceBlock(block, rank, ranks, first=index == 0, last=index == len(blocks) - 1)
