import ctypes
import functools
import logging
import os

import torch


def record_routes(library, device, directory):
    import threading
    import time
    from pathlib import Path

    def dump():
        torch.cuda.set_device(device)
        for phase in ('before', 'after'):
            while not (directory / phase).exists():
                time.sleep(0.25)
            samples = (ctypes.c_uint16 * (8192 * 353))()
            count = ctypes.c_uint()
            status = library.dump_routes(samples, ctypes.byref(count))
            if status:
                raise RuntimeError(f'Route capture failed: {status}')
            path = directory / f'{phase}.{os.getpid()}.{count.value}.bin'
            temp = path.with_suffix('.tmp')
            temp.write_bytes(bytes(samples))
            temp.replace(path)

    directory = Path(directory)
    threading.Thread(target=dump, daemon=True).start()


def load_sort():
    library = ctypes.CDLL(os.environ['WELM_SORT11_LIB'])
    launch = library.launch_sort11
    pointer = ctypes.c_void_p
    launch.argtypes = [pointer, ctypes.c_int, ctypes.c_int, pointer, pointer, pointer, pointer]
    launch.restype = ctypes.c_int
    trace = os.environ.get('WELM_ROUTE_TRACE_DIR')
    recording = False

    def sort(routes):
        nonlocal recording
        if trace and not recording:
            record_routes(library, routes.device, trace)
            recording = True
        rows = routes.shape[0]
        storage = torch.empty(rows * 11 * 17 + 1, dtype=torch.int32, device=routes.device)
        tokens, experts, valid = storage.split((rows * 11 * 16, rows * 11, 1))
        status = launch(routes.data_ptr(), routes.dtype == torch.int64, rows, tokens.data_ptr(),
                        experts.data_ptr(), valid.data_ptr(), torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError(f'WeLM sort11 launch failed: {status}')
        return tokens, None, experts, valid, None, None

    return sort


def patch_sort(module):
    original = module.moe_sorting_ck
    sort = load_sort()
    logged = False

    @functools.wraps(original)
    def dispatch(topk_ids, topk_weights, num_experts, model_dim, moebuf_dtype, block_size=32,
                 expert_mask=None, need_moe_buf=True):
        nonlocal logged
        if (not need_moe_buf and expert_mask is None and num_experts == 513 and model_dim == 2048
                and block_size == 16 and moebuf_dtype == torch.bfloat16
                and topk_ids.shape[1] == 11 and 1 <= topk_ids.shape[0] <= 32
                and topk_ids.dtype in (torch.int32, torch.int64) and topk_ids.is_contiguous()
                and topk_ids.is_cuda and torch.cuda.is_current_stream_capturing()):
            if not logged:
                logging.getLogger(__name__).info('WeLM sort11 active: E513 BM16 graph decode')
                logged = True
            return sort(topk_ids)
        return original(topk_ids, topk_weights, num_experts, model_dim, moebuf_dtype,
                        block_size, expert_mask, need_moe_buf)

    module.moe_sorting_ck = dispatch
