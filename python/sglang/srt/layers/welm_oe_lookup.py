import torch
import triton
import triton.language as tl


@triton.jit
def _lookup(table, output, token, start: tl.constexpr, end: tl.constexpr,
            width: tl.constexpr, offset: tl.constexpr):
    columns = tl.arange(0, width)
    valid = (token >= start) & (token < end)
    address = (token - start).to(tl.int64) * width + columns
    values = tl.load(table + address, mask=valid, other=0.)
    tl.store(output + offset + columns, values)


@triton.jit
def _lookup_2233(ids, previous, earlier, first, second, third, fourth, base, destination,
                 starts: tl.constexpr, ends: tl.constexpr, sizes: tl.constexpr,
                 vocab: tl.constexpr):
    row = tl.program_id(0)
    token = tl.load(ids + row)
    pair = token + tl.load(previous + row) * vocab
    triple = pair + tl.load(earlier + row) * (vocab * vocab)
    pair_hash = (pair * 2654435761) & 4294967295
    triple_hash = (triple * 2654435761) & 4294967295
    output = destination + row * 4096
    _lookup(first, output, pair_hash % sizes[0], starts[0], ends[0], 512, 0)
    _lookup(second, output, pair_hash % sizes[1], starts[1], ends[1], 512, 512)
    _lookup(third, output, triple_hash % sizes[2], starts[2], ends[2], 512, 1024)
    _lookup(fourth, output, triple_hash % sizes[3], starts[3], ends[3], 512, 1536)
    _lookup(base, output, token, starts[4], ends[4], 2048, 2048)


def lookup_2233(modules, ids, grams, sizes, vocab):
    inputs = (ids, grams.get_gram(2), grams.get_gram(3))
    if not all(item is not None and item.is_cuda and item.dtype == torch.int64
               and item.shape == ids.shape and item.ndim == 1 and item.is_contiguous() for item in inputs):
        return None
    if not all(module._use_triton_embedding(ids) and module.weight.is_contiguous()
               and module.weight.dtype == torch.bfloat16 and module.weight.shape[1] == width
               and module.shard_indices.num_added_elements == 0
               for module, width in zip(modules, (512, 512, 512, 512, 2048))):
        return None
    starts = tuple(module.shard_indices.org_vocab_start_index for module in modules)
    ends = tuple(module.shard_indices.org_vocab_end_index for module in modules)
    output = torch.empty((ids.numel(), 4096), device=ids.device, dtype=torch.bfloat16)
    _lookup_2233[(ids.numel(),)](*inputs, *(module.weight for module in modules), output,
                                 starts, ends, tuple(sizes), vocab, num_warps=4)
    return output
