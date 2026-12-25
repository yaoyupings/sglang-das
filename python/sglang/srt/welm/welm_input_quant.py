import torch
import triton
import triton.language as tl

from sglang.srt.layers.welmv4_op import _do_rms_norm

_peer_checked = 0


@triton.jit
def _input_quant(hidden, residual, gamma, output, residual_out, quant, scales, eps, incoming):
    row = tl.program_id(0)
    columns = tl.arange(0, 2048)
    offsets = row * 2048 + columns
    values = tl.load(hidden + offsets).to(tl.float32)
    if incoming is not None:
        other = tl.load(incoming + offsets).to(tl.float32)
        values = (values + other).to(tl.bfloat16).to(tl.float32)
    if residual is not None:
        values += tl.load(residual + offsets).to(tl.float32)
    weights = tl.load(gamma + columns)
    normalized = _do_rms_norm(values, weights, 2048, eps)
    tl.store(residual_out + offsets, normalized)
    rounded = normalized.to(tl.bfloat16)
    if output is not None:
        tl.store(output + offsets, rounded)
    source = rounded.to(tl.float32)
    peak = tl.max(tl.abs(source))
    inverse = tl.where(peak == 0., 0., tl.math.div_rn(448., peak))
    tl.store(scales + row, tl.math.div_rn(peak, 448.))
    tl.store(quant + offsets, (source * inverse).to(tl.float8e4nv))


def input_quant(hidden, residual, weight, eps, return_bf16=True, incoming=None):
    rows = hidden.shape[0]
    assert hidden.shape == (rows, 2048) and hidden.is_contiguous()
    assert weight.shape == (2048,) and weight.is_contiguous()
    assert residual is None or (residual.shape == hidden.shape and residual.is_contiguous())
    output = torch.empty_like(hidden, dtype=torch.bfloat16) if return_bf16 else None
    residual_out = torch.empty_like(hidden, dtype=torch.float32)
    quant = torch.empty_like(hidden, dtype=torch.float8_e4m3fn)
    scales = torch.empty((rows, 1), dtype=torch.float32, device=hidden.device)
    _input_quant[(rows,)](hidden, residual, weight, output, residual_out, quant, scales, eps, incoming, num_warps=4)
    return output, residual_out, (quant, scales)


def peer_input_quant(state, hidden, residual, weight, eps, return_bf16):
    global _peer_checked
    if hidden.data_ptr() != state['output'] or hidden.shape != (state['rows'], 2048):
        raise RuntimeError('Deferred MoE output changed before input quantization')
    result = input_quant(hidden, residual, weight, eps, return_bf16, state['incoming'])
    if _peer_checked < 8:
        combined = state.get('reference')
        if combined is None:
            raise RuntimeError('Missing peer input reference')
        reference = input_quant(combined, residual, weight, eps, return_bf16)
        for expected, actual in zip((*reference[:2], *reference[2]), (*result[:2], *result[2])):
            if expected is not None and not torch.equal(expected.view(torch.uint8), actual.view(torch.uint8)):
                raise RuntimeError('Peer input quantization mismatch')
        _peer_checked += 1
        if _peer_checked == 8:
            print('WeLM peer input verified', hidden.shape, flush=True)
    return result
