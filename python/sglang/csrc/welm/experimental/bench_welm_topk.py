import torch
import triton
import triton.language as tl

from bench_welm_decode import compare, welmv4_fast_op


@triton.jit
def _select(partials, bias, output, weights, indices, rows, splits: tl.constexpr,
            strategy: tl.constexpr, gather: tl.constexpr):
    row = tl.program_id(0)
    experts = tl.arange(0, 512)
    logits = tl.full((512,), 0., tl.float32)
    for split in tl.static_range(splits):
        logits += tl.load(partials + (split * rows + row) * 512 + experts)
    scores = 1.0 / (1.0 + tl.exp(-logits))
    tl.store(output + row * 512 + experts, scores)
    scores = tl.where(scores == scores, scores, -float('inf'))
    routing = scores + tl.load(bias + experts) + 0.0
    rank = (experts % 128 // 4) * 16 + (experts // 128) * 4 + experts % 4
    bits = routing.to(tl.int32, bitcast=True)
    ordered = tl.where(bits >= 0, bits, bits ^ 0x7fffffff)
    low = (511 - rank) * 512 + experts
    key = (ordered.to(tl.int64) << 32) | low.to(tl.int64)
    positions = tl.arange(0, 16)
    if strategy == 1:
        chosen = (tl.topk(key, 16) & 511).to(tl.int32)
    else:
        chosen = tl.zeros((16,), tl.int32)
        for step in tl.static_range(10):
            if strategy == 2:
                highest = tl.max(ordered, 0)
                winner = tl.max(tl.where(ordered == highest, low, -1), 0) & 511
                ordered = tl.where(experts == winner, -2147483648, ordered)
            else:
                winner = (tl.max(key, 0) & 511).to(tl.int32)
                key = tl.where(experts == winner, -9223372036854775807 - 1, key)
            chosen = tl.where(positions == step, winner, chosen)
    if gather:
        values = tl.gather(scores, chosen, axis=0)
    else:
        tl.debug_barrier()
        values = tl.load(output + row * 512 + chosen)
        values = tl.where(values == values, values, -float('inf'))
    tl.store(weights + row * 11 + positions, values, mask=positions < 10)
    tl.store(indices + row * 11 + positions, chosen, mask=positions < 10)
    tl.store(weights + row * 11 + 10, 1.)
    tl.store(indices + row * 11 + 10, 512)


def bench(rows, splits):
    partials = torch.randn(splits, rows, 512, device='cuda')
    bias = torch.randn(512, device='cuda') * 0.01
    bias[:32] = 0
    partials[:, 0, :] = 0
    partials[:, 0, :32] = 10

    def run(strategy, gather):
        output = torch.empty(rows, 512, device='cuda')
        weights = torch.empty(rows, 11, device='cuda')
        indices = torch.empty(rows, 11, device='cuda', dtype=torch.int64)
        args = partials, bias, output, weights, indices, rows
        if strategy < 0:
            welmv4_fast_op._welm_router_topk_kernel[(rows,)](*args, 512, splits, 10, True, 512,
                                                            MAX32=strategy == -2, num_warps=1)
        else:
            _select[(rows,)](*args, splits, strategy, gather, num_warps=1)
        return weights, indices, output

    print(rows, end=' ')
    candidates = {'original': lambda: run(-1, False), 'max32': lambda: run(-2, True)}
    for strategy in (0, 1, 2):
        for gather in (False, True):
            candidates[f'{strategy}/{gather}'] = lambda strategy=strategy, gather=gather: run(strategy, gather)
    compare(candidates, 100 if rows < 100 else 20)


if __name__ == '__main__':
    torch.manual_seed(42)
    for rows, splits in [(14, 16), (16, 16), (18, 8), (20, 8), (24, 8), (8192, 1), (18432, 1), (24512, 1)]:
        bench(rows, splits)
