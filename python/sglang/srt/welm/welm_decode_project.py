import ctypes
import os

import torch
import triton
import triton.language as tl


_launch = None


def prepare_head(weight):
    from lightop.quant.fp8 import per_token_quant_fp8

    if weight.shape != (77824, 2048) or weight.dtype != torch.bfloat16 or not weight.is_cuda:
        raise ValueError('Expected TP2 BF16 WeLM vocabulary shard')
    values = weight.detach().float()
    factors = values.abs().amax(-1, keepdim=True).clamp_min_(1e-12) / 448
    packed = (values / factors).to(torch.float8_e4m3fn).contiguous()
    reported = False

    def apply(source):
        nonlocal reported
        rows = source.shape[0]
        tile = (16, 32, 256, 1) if rows <= 16 else (32, 64, 256, 2) if rows <= 32 else (64, 128, 128, 4)
        inputs, scales = per_token_quant_fp8(source.contiguous(), dtype=packed.dtype)
        output = source.new_empty((rows, packed.shape[0]))
        project(inputs, packed, scales, factors, output, tile)
        if not reported and torch.cuda.is_current_stream_capturing():
            print('WeLM TP2 FP8 lm_head captured', rows, flush=True)
            reported = True
        return output

    return apply


def pack_weight(weights):
    width, depth = weights.shape
    padded = torch.nn.functional.pad(weights.view(torch.uint8), (0, 0, 0, -width % 16))
    return padded.view(-1, 16, depth // 64, 4, 16).permute(0, 2, 3, 1, 4).contiguous().view(weights.dtype)


def skinny(inputs, weights, scales, factors, output, tile):
    global _launch
    if _launch is None:
        library = ctypes.CDLL(os.environ['WELM_SKINNY_FP8_LIB'])
        _launch = library.skinny
        _launch.packed = bool(library.skinny_layout())
        _launch.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
    rows, depth = inputs.shape
    width = factors.numel()
    layout = ((width + 15) // 16, depth // 64, 4, 16, 16) if _launch.packed else (width, depth)
    tensors = (inputs, weights, scales, factors, output)
    if not (weights.shape == layout and output.shape == (rows, width) and output.data_ptr() % 8 == 0
            and inputs.data_ptr() % 16 == weights.data_ptr() % 16 == 0
            and scales.numel() == rows and factors.numel() == width
            and inputs.dtype == weights.dtype == torch.float8_e4m3fn and output.dtype == torch.bfloat16
            and scales.dtype == factors.dtype == torch.float32 and inputs.is_cuda
            and all(tensor.device == inputs.device and tensor.is_contiguous() for tensor in tensors)):
        raise ValueError('Unsupported skinny FP8 buffers')
    status = _launch(*(tensor.data_ptr() for tensor in tensors), rows, width, depth, *tile,
                     torch.cuda.current_stream(inputs.device).cuda_stream)
    if status:
        raise RuntimeError(f'Skinny FP8 projection failed: {status}')
    return output


@triton.jit
def _project(inputs, weights, scales, factors, output, rows, width: tl.constexpr, depth: tl.constexpr,
             block_rows: tl.constexpr, block_cols: tl.constexpr, block_depth: tl.constexpr):
    cols = tl.program_id(0) * block_cols + tl.arange(0, block_cols)
    tokens = tl.program_id(1) * block_rows + tl.arange(0, block_rows)
    inner = tl.arange(0, block_depth)
    acc = tl.zeros((block_rows, block_cols), tl.float32)
    for offset in tl.static_range(0, depth, block_depth):
        left = tl.load(inputs + tokens[:, None] * depth + offset + inner[None, :], tokens[:, None] < rows, 0.)
        right = tl.load(weights + cols[:, None] * depth + offset + inner[None, :], cols[:, None] < width, 0.)
        acc = tl.dot(left, tl.trans(right), acc)
    token_scale = tl.load(scales + tokens, tokens < rows, 0.)
    channel_scale = tl.load(factors + cols, cols < width, 0.)
    result = acc * channel_scale[None, :] * token_scale[:, None]
    tl.store(output + tokens[:, None] * width + cols[None, :], result,
             (tokens[:, None] < rows) & (cols[None, :] < width))


def project(inputs, weights, scales, factors, output, tile):
    rows, depth = inputs.shape
    width = weights.shape[0]
    block_rows, block_cols, block_depth, warps = tile
    assert depth % block_depth == 0 and weights.shape[1] == depth and output.shape == (rows, width)
    assert scales.numel() == rows and factors.numel() == width
    assert inputs.dtype == weights.dtype == torch.float8_e4m3fn and output.dtype == torch.bfloat16
    assert scales.dtype == factors.dtype == torch.float32
    assert all(tensor.device == inputs.device and tensor.is_contiguous() for tensor in (inputs, weights, scales, factors, output))
    _project[(triton.cdiv(width, block_cols), triton.cdiv(rows, block_rows))](
        inputs, weights, scales, factors, output, rows, width, depth, block_rows, block_cols, block_depth,
        num_warps=warps, num_stages=1)
    return output
