import torch
import triton
import triton.language as tl
from bench_welm_gate_quant import timed
from sglang.srt.layers.welmv4_op import (
    _do_rms_norm, _get_num_sms, mmq_style_norm_after_attn, mmq_style_norm_after_attn_kernel,
)


@triton.jit
def _single(hidden, residual, first, second, output, skip, quant, scales, eps):
    row = tl.program_id(0)
    columns = tl.arange(0, 2048)
    offsets = row * 2048 + columns
    source = tl.load(hidden + offsets)
    previous = tl.load(residual + offsets)
    first_gamma = tl.load(first + columns)
    second_gamma = tl.load(second + columns)
    combined = _do_rms_norm(source, first_gamma, 2048, eps).to(tl.bfloat16) + previous
    tl.store(skip + offsets, combined)
    normalized = _do_rms_norm(combined, second_gamma, 2048, eps).to(tl.bfloat16)
    tl.store(output + offsets, normalized)
    values = normalized.to(tl.float32)
    scale = tl.max(tl.abs(values)) * (1.0 / 448.)
    scale = tl.where(scale == 0., 1., scale)
    tl.store(scales + row, scale)
    tl.store(quant + offsets, (values * tl.math.div_rn(1., scale)).to(tl.float8e4nv))


@torch.inference_mode()
def compare(rows):
    hidden = torch.randn(rows, 2048, device='cuda', dtype=torch.bfloat16)
    residual = torch.randn_like(hidden, dtype=torch.float32)
    hidden[0].zero_()
    residual[0].zero_()
    weights = [torch.randn_like(hidden[0]) for index in range(2)]
    quant = torch.empty_like(hidden, dtype=torch.float8_e4m3fn)
    scales = torch.empty(rows, 1, device='cuda', dtype=torch.float32)
    output, skip, unused = mmq_style_norm_after_attn(
        hidden, residual, *weights, 1e-5, quant_out=(quant, scales), return_fp32=False, aiter_quant=True)
    expected = (output, skip, quant, scales)
    actual = [torch.empty_like(buffer) for buffer in expected]
    for factor in (8, 0, -1):
        grid = min(rows, _get_num_sms(multiplier=factor)) if factor > 0 else rows

        def run():
            if factor == -1:
                return _single[(rows,)](hidden, residual, *weights, *actual, 1e-5, num_warps=4)
            mmq_style_norm_after_attn_kernel[(grid,)](
                hidden, residual, *weights, *actual[:2], None, rows, 2048, 1e-5, grid, 2048,
                *actual[2:], QUANT=True, AITER_QUANT=True)

        for buffer in actual:
            buffer.view(torch.uint8).fill_(255)
        run()
        assert all(torch.equal(before.view(torch.uint8), after.view(torch.uint8))
                   for before, after in zip(expected, actual)), (rows, factor)
        print(rows, factor, grid, timed(run), flush=True)


if __name__ == '__main__':
    torch.manual_seed(42)
    for size in (4096, 9193, 14336, 14559, 15360, 19731, 24512):
        compare(size)
