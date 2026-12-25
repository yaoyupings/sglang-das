import os

import torch
import triton
import triton.language as tl


@triton.jit
def _gate_quant(gate, source, output, scales, gate_stride, descale, prefix_rows, indices, keep,
                PRECISE: tl.constexpr, HEADS: tl.constexpr):
    row = tl.program_id(0)
    source_row = row
    if indices is not None:
        source_row = tl.load(indices + tl.minimum(row, keep - 1)).to(tl.int32)
    head = tl.arange(0, 16)
    column = tl.arange(0, 256)
    valid = head < HEADS
    offsets = row * 3072 + head[:, None] * 256 + column[None, :]
    logits = tl.load(gate + source_row * gate_stride + head, valid, 0.).to(tl.float32)
    weights = tl.sigmoid(logits).to(tl.bfloat16)
    values = tl.load(source + (source_row - row) * 3072 + offsets, valid[:, None], 0.)
    if descale is not None:
        multiplier = tl.where(source_row < prefix_rows, tl.load(descale).to(tl.float32), 1.)
        values = (values.to(tl.float32) * multiplier).to(tl.bfloat16)
    gated = (values * weights[:, None]).to(tl.bfloat16).to(tl.float32)
    peak = tl.max(tl.abs(gated))
    if PRECISE:
        scale = tl.math.div_rn(peak, 448.)
        inverse = tl.math.div_rn(448., peak)
    else:
        scale = peak / 448.
        inverse = 448. / peak
    tl.store(scales + row, scale)
    quantized = gated * tl.where(peak == 0., 0., inverse)
    tl.store(output + offsets, quantized.to(tl.float8e4nv), valid[:, None])


@triton.jit
def _four_heads(gate, source, multiplier):
    heads = tl.arange(0, 4)
    columns = tl.arange(0, 256)
    logits = tl.load(gate + heads).to(tl.float32)
    weights = tl.sigmoid(logits).to(tl.bfloat16)
    values = tl.load(source + heads[:, None] * 256 + columns[None, :])
    values = (values.to(tl.float32) * multiplier).to(tl.bfloat16)
    return (values * weights[:, None]).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _gate_groups(gate, source, output, scales, gate_stride, descale, prefix_rows):
    row = tl.program_id(0)
    gate += row * gate_stride
    source += row * 3072
    multiplier = tl.where(row < prefix_rows, tl.load(descale).to(tl.float32), 1.)
    first = _four_heads(gate, source, multiplier)
    second = _four_heads(gate + 4, source + 1024, multiplier)
    third = _four_heads(gate + 8, source + 2048, multiplier)
    peak = tl.max(tl.maximum(tl.maximum(tl.abs(first), tl.abs(second)), tl.abs(third)))
    tl.store(scales + row, tl.math.div_rn(peak, 448.))
    inverse = tl.where(peak == 0., 0., tl.math.div_rn(448., peak))
    offsets = row * 3072 + tl.arange(0, 4)[:, None] * 256 + tl.arange(0, 256)[None, :]
    tl.store(output + offsets, (first * inverse).to(tl.float8e4nv))
    tl.store(output + offsets + 1024, (second * inverse).to(tl.float8e4nv))
    tl.store(output + offsets + 2048, (third * inverse).to(tl.float8e4nv))


_reported = False
_grouped = os.environ.get('WELM_GATE_GROUPS') == '1'
_verified_pitches = set()


def gate_quant(gate, source, descale=None, prefix_rows=0, precise=True, warps=2, indices=None, pad=0):
    global _reported
    rows = source.shape[0]
    assert source.shape == (rows, 3072) and source.is_contiguous() and source.dtype == torch.bfloat16
    assert gate.shape == (rows, 12) and gate.stride(1) == 1 and gate.device == source.device
    keep = 0
    if indices is not None:
        assert indices.ndim == 1 and indices.is_contiguous() and indices.device == source.device
        assert indices.dtype in (torch.int32, torch.int64) and indices.numel() > 0
        keep = indices.numel()
        rows = max(keep, pad)
    output = torch.empty((rows, 3072), device=source.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty((rows, 1), dtype=torch.float32, device=source.device)
    pitch = gate.stride(0)
    if (_grouped and indices is None and precise and descale is not None and 4096 <= rows <= 32768
            and pitch in (3648, 4160) and gate.dtype == torch.bfloat16 and not torch.cuda.is_current_stream_capturing()):
        _gate_groups[(rows,)](gate, source, output, scales, pitch, descale, prefix_rows, num_warps=1)
        if pitch not in _verified_pitches:
            reference = torch.empty_like(output)
            factors = torch.empty_like(scales)
            _gate_quant[(rows,)](gate, source, reference, factors, pitch, descale, prefix_rows,
                                None, 0, PRECISE=True, HEADS=12, num_warps=2)
            if not (torch.equal(output.view(torch.uint8), reference.view(torch.uint8))
                    and torch.equal(scales.view(torch.uint8), factors.view(torch.uint8))):
                raise RuntimeError('WeLM grouped gate mismatch')
            _verified_pitches.add(pitch)
            print('WeLM grouped gate verified', pitch, flush=True)
    else:
        _gate_quant[(rows,)](gate, source, output, scales, pitch, descale, prefix_rows,
                            indices, keep, PRECISE=precise, HEADS=12, num_warps=warps)
    if not _reported and descale is not None:
        print('WeLM gate_quant active', rows, prefix_rows, flush=True)
        _reported = True
    return output, scales
