import ctypes
import functools
import os
from contextvars import ContextVar

import torch
import torch.distributed as dist


pending = ContextVar('welm_peer_sum', default=None)


def patch_peer_sum(module):
    original = module.triton_moe_sum
    threads = int(os.environ.get('WELM_PEER_SUM_THREADS', '64'))
    if threads not in (64, 128, 256):
        raise ValueError('Invalid peer reduction thread count')
    peer = None
    checked = 0
    deferred_checks = 0

    @functools.wraps(original)
    def dispatch(source, output, scale, *args, **kwargs):
        nonlocal peer, checked, deferred_checks
        state = pending.get()
        if (state is None or args or kwargs or not isinstance(scale, (float, int))
                or source.shape != (state['rows'], 11, 2048) or output.shape != (state['rows'], 2048)
                or source.dtype != torch.bfloat16 or output.dtype != torch.bfloat16
                or not source.is_contiguous() or not output.is_contiguous()
                or source.data_ptr() % 16 or output.data_ptr() % 16):
            return original(source, output, scale, *args, **kwargs)
        if 'output' in state:
            raise RuntimeError('Multiple MoE reductions in one peer scope')
        if peer is None:
            from sglang.srt.distributed import get_tp_group
            group = get_tp_group()
            if group.world_size != 2:
                raise RuntimeError('Peer sum requires TP2')
            peer = PeerSum(os.environ['WELM_PEER_SUM_LIB'], group.cpu_group, group.device_group)
        defer = state.get('defer', False)
        if checked < 8 or (defer and deferred_checks < 8):
            reference = torch.empty_like(output)
            original(source, reference, scale)
            dist.all_reduce(reference, group=peer.group)
        incoming = peer.run(source, output, scale, threads, defer=defer)
        if incoming is not None:
            state['incoming'] = incoming
            if deferred_checks < 8:
                state['reference'] = reference
                deferred_checks += 1
        if checked < 8:
            actual = output
            if defer:
                actual = output.clone()
                peer.combine(actual, incoming.data_ptr())
            if not torch.equal(reference.view(torch.int16), actual.view(torch.int16)):
                raise RuntimeError('Peer sum differs from original TP2 reduction')
            checked += 1
            if checked == 8:
                print('WeLM peer sum verified', output.shape, 'threads', threads, flush=True)
        state['output'] = output.data_ptr()

    module.triton_moe_sum = dispatch


class PeerSum:
    def __init__(self, path, cpu_group, device_group):
        from sglang.srt.layers import welm_arn

        self.library = ctypes.CDLL(path)
        self.group = device_group
        self.flag = torch.zeros(1, device='cuda', dtype=torch.int32)
        self.slot = 0
        self.capacity = 32768 * 4096
        pointer = ctypes.c_void_p
        integer = ctypes.c_int
        self.library.peer_sum.argtypes = [pointer, pointer, pointer, integer, ctypes.c_float, integer, pointer]
        self.library.peer_combine.argtypes = [pointer, pointer, integer, pointer]
        welm_arn._lib()
        self.hip = welm_arn._HIP
        self.local = pointer()
        status = self.hip.hipMalloc(ctypes.byref(self.local), ctypes.c_size_t(2 * self.capacity))
        if status:
            raise RuntimeError(f'Peer buffer allocation failed: {status}')
        handles = [None, None]
        dist.all_gather_object(handles, welm_arn._ipc_handle(self.local.value), group=cpu_group)
        self.remote = welm_arn._ipc_open(handles[1 - dist.get_rank(cpu_group)])
        dist.barrier(group=cpu_group)

    def run(self, source, output, scale, threads, defer=False):
        rows = output.shape[0]
        if not 1 <= rows <= self.capacity // 4096:
            raise ValueError('Peer sum exceeds buffer capacity')
        offset = self.slot * self.capacity
        self.slot ^= 1
        stream = torch.cuda.current_stream().cuda_stream
        status = self.library.peer_sum(source.data_ptr(), output.data_ptr(), self.remote + offset,
                                       rows, scale, threads, stream)
        if status:
            raise RuntimeError(f'Peer send failed: {status}')
        dist.all_reduce(self.flag, group=self.group)
        if defer:
            from .welm_peer_norm import Address
            return Address(self.local.value + offset)
        self.combine(output, self.local.value + offset)

    def combine(self, output, incoming):
        stream = torch.cuda.current_stream().cuda_stream
        status = self.library.peer_combine(output.data_ptr(), incoming, output.shape[0], stream)
        if status:
            raise RuntimeError(f'Peer combine failed: {status}')

    def close(self, group):
        torch.cuda.synchronize()
        dist.barrier(group=group)
        self.hip.hipIpcCloseMemHandle(ctypes.c_void_p(self.remote))
        dist.barrier(group=group)
        self.hip.hipFree(self.local)
