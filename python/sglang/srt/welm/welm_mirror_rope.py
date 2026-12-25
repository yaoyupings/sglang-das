import torch
import triton
import triton.language as tl
from sglang.srt.layers.welmv4_op import _rope


@triton.jit
def _fp8(values, inverse):
    return tl.minimum(tl.maximum(values.to(tl.bfloat16).to(tl.float32) * inverse, -448.), 448.)


@triton.jit
def _mirror(query, key, weight, positions, cache, indices, output, rows, eps,
            query_stride: tl.constexpr, key_stride: tl.constexpr, slots=None, inverse=1.):
    token = tl.program_id(0)
    half = tl.arange(0, 32)
    if token < rows:
        position = tl.load(positions + token)
        cosine = tl.load(cache + position * 64 + half)
        sine = tl.load(cache + position * 64 + 32 + half)
        cols = tl.arange(0, 256)
        values = tl.load(key + token * key_stride + cols[None, :]).to(tl.float32)
        gamma = tl.load(weight + cols)
        inv = tl.math.rsqrt(tl.sum(values * values, axis=-1) / 256 + eps)
        normalized = (values * inv[:, None] * gamma[None, :]).to(tl.bfloat16)
        first, second = normalized.reshape(2, 128).trans(1, 0).split()
        prefix, tail = second.reshape(2, 64).trans(1, 0).split()
        left, right = tail.reshape(2, 32).trans(1, 0).split()
        rotated_left = left * cosine - right * sine
        rotated_right = left * sine + right * cosine
        if slots is not None:
            dest = output + tl.load(slots + token).to(tl.int64) * 256
            tl.store(dest + cols[None, :], _fp8(normalized, inverse), cols[None, :] < 192)
            tl.store(dest + 192 + half, _fp8(rotated_left, inverse))
            tl.store(dest + 224 + half, _fp8(rotated_right, inverse))
        else:
            dest = output + token * 256
            tl.store(dest + cols[None, :], normalized, cols[None, :] < 192)
            tl.store(dest + 192 + half, rotated_left)
            tl.store(dest + 224 + half, rotated_right)
    else:
        request = token - rows
        position = tl.load(positions + tl.load(indices + request))
        cosine = tl.load(cache + position * 64 + half)
        sine = tl.load(cache + position * 64 + 32 + half)
        _rope(query + request * query_stride + 192, cosine, sine, 12, 16, 256, 64)


def mirror_rope(query, key, weight, positions, cache, indices, eps, warps=4):
    output = torch.empty(key.shape, dtype=key.dtype, device=key.device)
    _mirror[(key.shape[0] + query.shape[0],)](
        query, key, weight, positions, cache, indices, output, key.shape[0], eps,
        query.stride(0), key.stride(0), num_warps=warps)
    return query, output


def mirror_store(key, value, weight, positions, cache, eps, buffers, slots):
    from .welm_page_store import _page_store

    dest_key, dest_value, scales = buffers
    rows = key.shape[0]
    _mirror[(rows,)](key, key, weight, positions, cache, positions, dest_key, rows, eps,
                     key.stride(0), key.stride(0), slots, 1. / scales[0], num_warps=4)
    _page_store[(triton.cdiv(rows, 32) * 2,)](
        None, value, None, dest_value, slots, rows, 1., 1. / scales[1],
        value.stride(0), 32, 128, num_warps=4)
