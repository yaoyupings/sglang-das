import ctypes
import functools
import os

import torch


def patch_prefill(module):
    library = ctypes.CDLL(os.environ['WELM_PREFILL_MOE_LIB'])
    threads = int(os.environ.get('WELM_PREFILL_SILU_THREADS', '256'))
    if threads not in (64, 128, 256):
        raise ValueError('Invalid prefill SiLU thread count')
    pointer = ctypes.c_void_p
    integer = ctypes.c_int
    align = library.launch_align11
    align.argtypes = [pointer, integer, integer, pointer] + [pointer, pointer, pointer, integer] * 2 + [pointer]
    activate = library.launch_silu256
    activate.argtypes = [pointer, pointer, pointer, integer, integer, pointer]
    original_align = module.moe_align_block_size_dual
    original_activate = module.moe_c_silu_and_mul_quant_fp8
    logged = set()

    @functools.wraps(original_align)
    def dual(topk_ids, block_size, block_size2, num_experts, expert_map=None):
        if not (num_experts == 513 and expert_map is None and topk_ids.ndim == 2
                and topk_ids.shape[1] == 11 and 4096 <= topk_ids.shape[0] <= 32768
                and topk_ids.dtype in (torch.int32, torch.int64) and topk_ids.is_cuda and topk_ids.is_contiguous()
                and block_size in (64, 128, 256) and block_size2 in (16, 32, 64, 128, 256)):
            return original_align(topk_ids, block_size, block_size2, num_experts, expert_map)
        first = module._allocate_dual_align(topk_ids, block_size, num_experts)
        second = module._allocate_dual_align(topk_ids, block_size2, num_experts)
        workspace = torch.zeros(2064, device=topk_ids.device, dtype=torch.int32)
        status = align(topk_ids.data_ptr(), topk_ids.dtype == torch.int64, topk_ids.numel(), workspace.data_ptr(),
                       *(tensor.data_ptr() for tensor in first), block_size,
                       *(tensor.data_ptr() for tensor in second), block_size2, torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError(f'WeLM align failed: {status}')
        if 'align' not in logged:
            print('WeLM prefill align active', topk_ids.shape, block_size, block_size2, flush=True)
            logged.add('align')
        return first, second

    @functools.wraps(original_activate)
    def silu(out_fp8, out_scale, input):
        if not (input.ndim == 2 and input.shape[1] == 512 and 4096 * 11 <= input.shape[0] <= 32768 * 11
                and input.dtype == torch.bfloat16 and out_fp8.dtype == torch.float8_e4m3fn
                and out_scale.dtype == torch.float32 and out_fp8.shape == (input.shape[0], 256)
                and out_scale.shape == (input.shape[0], 1) and input.is_cuda
                and input.device == out_fp8.device == out_scale.device
                and all(tensor.is_contiguous() and tensor.data_ptr() % 16 == 0 for tensor in (input, out_fp8, out_scale))):
            return original_activate(out_fp8, out_scale, input)
        status = activate(input.data_ptr(), out_fp8.data_ptr(), out_scale.data_ptr(), input.shape[0],
                          threads, torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError(f'WeLM silu failed: {status}')
        if 'silu' not in logged:
            print('WeLM prefill silu active', input.shape, 'threads', threads, flush=True)
            logged.add('silu')

    module.moe_align_block_size_dual = dual
    module.moe_c_silu_and_mul_quant_fp8 = silu
