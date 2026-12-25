import ctypes
import os
from contextvars import ContextVar

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from sglang.srt.layers.welmv4_op import _do_rms_norm

pending = ContextVar('welm_peer_norm', default=None)
_peer = None
_checked = 0
_project_checked = 0
_projection = None


class Address:
    dtype = torch.bfloat16

    def __init__(self, address):
        self.address = address

    def data_ptr(self):
        return self.address


@triton.jit
def _copy(source, destination, block: tl.constexpr):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    tl.store(destination + offsets, tl.load(source + offsets))


@triton.jit
def _norm(hidden, incoming, residual, first, second, output, skip, quant, scales, eps):
    row = tl.program_id(0)
    columns = tl.arange(0, 2048)
    offsets = row * 2048 + columns
    other = tl.load(incoming + offsets)
    local = tl.load(hidden + offsets)
    previous = tl.load(residual + offsets)
    first_gamma = tl.load(first + columns)
    second_gamma = tl.load(second + columns)
    source = (local.to(tl.float32) + other.to(tl.float32)).to(tl.bfloat16)
    combined = _do_rms_norm(source, first_gamma, 2048, eps).to(tl.bfloat16) + previous
    tl.store(skip + offsets, combined)
    normalized = _do_rms_norm(combined, second_gamma, 2048, eps).to(tl.bfloat16)
    tl.store(output + offsets, normalized)
    values = normalized.to(tl.float32)
    scale = tl.max(tl.abs(values)) * (1.0 / 448.)
    scale = tl.where(scale == 0., 1., scale)
    tl.store(scales + row, scale)
    tl.store(quant + offsets, (values * tl.math.div_rn(1., scale)).to(tl.float8e4nv))


def peer_norm(peer, hidden, residual, weights, outputs, eps, pull, block):
    rows = hidden.shape[0]
    assert hidden.shape == (rows, 2048) and 0 < rows <= peer.capacity // 4096
    offset = peer.slot * peer.capacity
    peer.slot ^= 1
    local = Address(peer.local.value + offset)
    remote = Address(peer.remote + offset)
    if not pull or hidden.data_ptr() != local.data_ptr():
        _copy[(rows * 2048 // block,)](hidden, local if pull else remote, block, num_warps=4)
    dist.all_reduce(peer.flag, group=peer.group)
    _norm[(rows,)](hidden, remote if pull else local, residual, *weights, *outputs, eps, num_warps=4)


class Projection:
    def __init__(self, path, peer):
        self.peer = peer
        self.project = ctypes.CDLL(path).welm_project
        self.project.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int, ctypes.c_void_p]
        device = peer.flag.device
        storage = torch._C._construct_storage_from_data_pointer(peer.local.value, device, 2 * peer.capacity)
        self.buffers = torch.empty(0, device=device, dtype=torch.bfloat16).set_(storage, 0, (2, 32768, 2048))

    def __call__(self, packed, weight, scales, factors):
        rows = packed.shape[0]
        if (packed.shape != (rows, 3072) or weight.shape != (2048, 3072) or not 4096 <= rows <= 32768
                or packed.dtype != torch.float8_e4m3fn or weight.dtype != packed.dtype
                or scales.numel() != rows or factors.numel() != 2048
                or scales.dtype != torch.float32 or factors.dtype != torch.float32
                or any(not tensor.is_contiguous() or tensor.device != self.buffers.device
                       for tensor in (packed, weight, scales, factors))):
            raise ValueError('Unsupported direct projection input')
        output = self.buffers[self.peer.slot, :rows]
        status = self.project(packed.data_ptr(), weight.data_ptr(), scales.data_ptr(), factors.data_ptr(),
                              output.data_ptr(), rows, torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError(f'Direct projection failed: {status}')
        return output


def get_peer():
    global _peer
    from sglang.srt.distributed import get_tp_group
    from .welm_peer_sum import PeerSum
    if _peer is None:
        group = get_tp_group()
        if group.world_size != 2:
            raise RuntimeError('Peer norm requires TP2')
        _peer = PeerSum(os.environ['WELM_PEER_SUM_LIB'], group.cpu_group, group.device_group)
    return _peer


def direct_project(packed, weight, scales, factors, reference):
    global _projection, _project_checked
    if _projection is None:
        _projection = Projection(os.environ['WELM_PROJECTION_LIB'], get_peer())
    output = _projection(packed, weight, scales, factors)
    if _project_checked < 8:
        if not torch.equal(reference().view(torch.int16), output.view(torch.int16)):
            raise RuntimeError('Direct projection differs from original GEMM')
        _project_checked += 1
        if _project_checked == 8:
            print('WeLM direct projection verified', output.shape, flush=True)
    return output


def apply_norm(hidden, residual, first, second, eps, quant_out, return_fp32=True, aiter_quant=False):
    global _checked
    from sglang.srt.distributed import tensor_model_parallel_all_reduce
    from sglang.srt.layers.welmv4_op import mmq_style_norm_after_attn

    if (return_fp32 or not aiter_quant or quant_out is None or hidden.shape != residual.shape
            or hidden.dtype != torch.bfloat16 or residual.dtype != torch.float32
            or hidden.shape[1] != 2048 or not hidden.is_contiguous()
            or first.numel() != 2048 or second.numel() != 2048):
        raise RuntimeError('Unexpected deferred attention normalization')
    peer = get_peer()
    if _checked < 8:
        quant_ref = tuple(torch.empty_like(buffer) for buffer in quant_out)
        reference = mmq_style_norm_after_attn(tensor_model_parallel_all_reduce(hidden.clone()), residual,
                                              first, second, eps, quant_ref, False, True)
    outputs = (torch.empty_like(hidden), torch.empty_like(hidden, dtype=torch.float32), *quant_out)
    peer_norm(peer, hidden, residual.contiguous(), (first.contiguous(), second.contiguous()), outputs, eps, True, 1024)
    if _checked < 8:
        for expected, actual in zip((*reference[:2], *quant_ref), outputs):
            if not torch.equal(expected.view(torch.uint8), actual.view(torch.uint8)):
                raise RuntimeError('Peer norm differs from original TP2 normalization')
        _checked += 1
        if _checked == 8:
            print('WeLM peer norm verified', hidden.shape, flush=True)
    return outputs[0], outputs[1], None
