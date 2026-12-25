import triton
import triton.language as tl


@triton.jit
def _page_store(key, value, dest_key, dest_value, loc, rows, key_inv, value_inv,
                stride: tl.constexpr, tokens: tl.constexpr, width: tl.constexpr):
    block = tl.program_id(0)
    start = block // (256 // width) * tokens
    cols = block % (256 // width) * width + tl.arange(0, width)
    offsets = tl.arange(0, tokens)
    indices = start + offsets
    valid = indices < rows
    slots = tl.load(loc + indices, valid, other=-1).to(tl.int64)
    if key is not None:
        keys = tl.load(key + indices[:, None] * 256 + cols[None, :], valid[:, None], other=0.)
        packed_key = tl.minimum(tl.maximum(keys.to(tl.float32) * key_inv, -448.), 448.).to(dest_key.dtype.element_ty)
        tl.store(dest_key + slots[:, None] * 256 + cols[None, :], packed_key, valid[:, None])
    values = tl.load(value + indices[:, None] * stride + cols[None, :], valid[:, None], other=0.)
    packed_value = tl.minimum(tl.maximum(values.to(tl.float32) * value_inv, -448.), 448.).to(dest_value.dtype.element_ty)
    first = tl.load(loc + start).to(tl.int64)
    if tl.sum((slots != first + offsets).to(tl.int32), 0) == 0 and first % tokens == 0:
        base = tl.multiple_of(first // 64 * 16384 + first % 64, tokens)
        tl.store(dest_value + base + cols[:, None] * 64 + offsets[None, :], tl.trans(packed_value))
    else:
        addresses = slots // 64 * 16384 + slots % 64
        tl.store(dest_value + addresses[None, :] + cols[:, None] * 64, tl.trans(packed_value), valid[None, :])


def page_store(key, value, dest_key, dest_value, loc, scales, tokens=32, width=128, warps=4):
    rows = loc.numel()
    _page_store[(triton.cdiv(rows, tokens) * (256 // width),)](
        key, value, dest_key, dest_value, loc, rows, 1.0 / scales[0], 1.0 / scales[1],
        value.stride(0), tokens, width, num_warps=warps)
