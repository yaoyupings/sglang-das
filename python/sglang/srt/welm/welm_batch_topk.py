import triton
import triton.language as tl


@triton.jit
def single_topk(part, bias, weights, indices, reload: tl.constexpr, packed: tl.constexpr):
    row = tl.program_id(0)
    expert = tl.arange(0, 512)
    logits = tl.load(part + row * 512 + expert)
    scores = 1.0 / (1.0 + tl.exp(-logits))
    scores = tl.where(scores == scores, scores, -float('inf'))
    routing = scores + tl.load(bias + expert) + 0.0
    rank = (expert % 128 // 4) * 16 + (expert // 128) * 4 + expert % 4
    bits = routing.to(tl.int32, bitcast=True)
    ordered = tl.where(bits >= 0, bits, bits ^ 0x7fffffff)
    low = (511 - rank) * 512 + expert
    positions = tl.arange(0, 16)
    chosen = tl.zeros((16,), tl.int32)
    for step in tl.static_range(10):
        highest = tl.max(ordered, 0)
        winner = tl.max(tl.where(ordered == highest, low, -1), 0) & 511
        ordered = tl.where(expert == winner, -2147483648, ordered)
        chosen = tl.where(positions == step, winner, chosen)
    if reload:
        selected = tl.load(part + row * 512 + chosen)
        values = 1.0 / (1.0 + tl.exp(-selected))
        values = tl.where(values == values, values, -float('inf'))
    else:
        values = tl.gather(scores, chosen, axis=0)
    offsets = row * 11 + positions
    if packed:
        tl.store(weights + offsets, tl.where(positions == 10, 1., values), positions < 11)
        tl.store(indices + offsets, tl.where(positions == 10, 512, chosen), positions < 11)
    else:
        tl.store(weights + row * 11 + 10, 1.)
        tl.store(indices + row * 11 + 10, 512)
        tl.store(weights + offsets, values, positions < 10)
        tl.store(indices + offsets, chosen, positions < 10)


@triton.jit
def batch_topk(part, bias, weights, indices, rows, block: tl.constexpr, reload: tl.constexpr):
    row = tl.program_id(0) * block + tl.arange(0, block)
    expert = tl.arange(0, 512)
    mask = row < rows
    logits = tl.load(part + row[:, None] * 512 + expert[None, :], mask[:, None], 0.)
    scores = 1.0 / (1.0 + tl.exp(-logits))
    scores = tl.where(scores == scores, scores, -float('inf'))
    routing = scores + tl.load(bias + expert)[None, :] + 0.0
    rank = (expert % 128 // 4) * 16 + (expert // 128) * 4 + expert % 4
    bits = routing.to(tl.int32, bitcast=True)
    ordered = tl.where(bits >= 0, bits, bits ^ 0x7fffffff)
    low = (511 - rank) * 512 + expert
    positions = tl.arange(0, 16)
    chosen = tl.zeros((block, 16), tl.int32)
    for step in tl.static_range(10):
        highest = tl.max(ordered, 1)
        winner = tl.max(tl.where(ordered == highest[:, None], low[None, :], -1), 1) & 511
        ordered = tl.where(expert[None, :] == winner[:, None], -2147483648, ordered)
        chosen = tl.where(positions[None, :] == step, winner[:, None], chosen)
    if reload:
        selected = tl.load(part + row[:, None] * 512 + chosen, mask[:, None], 0.)
        values = 1.0 / (1.0 + tl.exp(-selected))
        values = tl.where(values == values, values, -float('inf'))
    else:
        values = tl.gather(scores, chosen, axis=1)
    offsets = row[:, None] * 11 + positions[None, :]
    valid = mask[:, None] & (positions[None, :] < 11)
    tl.store(weights + offsets, tl.where(positions[None, :] == 10, 1., values), valid)
    tl.store(indices + offsets, tl.where(positions[None, :] == 10, 512, chosen), valid)
