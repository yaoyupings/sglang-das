import functools
import logging
import os
from contextvars import ContextVar


mirror_prefill_rows = ContextVar('mirror_prefill_rows', default=None)
decode_activation = ContextVar('welm_decode_activation', default=None)


def patch_moe(module):
    from aiter.ops.triton import fused_moe

    if os.environ.get('WELM_ARN_MOE_FP8') == '1':
        import torch
        original_quant = module.per_token_quant_hip

        @functools.wraps(original_quant)
        def quantize(source, *args, **kwargs):
            pending = decode_activation.get()
            if pending is None or source.data_ptr() != pending['source'].data_ptr():
                return original_quant(source, *args, **kwargs)
            if (args or kwargs != {'quant_dtype': torch.float8_e4m3fn} or pending['used']
                    or source.shape != pending['source'].shape or source.dtype != torch.bfloat16
                    or not source.is_contiguous() or not torch.cuda.is_current_stream_capturing()):
                raise RuntimeError('Unexpected WeLM decode activation layout')
            pending['used'] = True
            if not getattr(quantize, 'reported', False):
                print('WeLM MoE decode consumes ARN FP8', source.shape[0], flush=True)
                quantize.reported = True
            return pending['packed']

        module.per_token_quant_hip = quantize

    original_sum = fused_moe.get_moe_sum_config
    original_gemm = module.try_get_optimal_moe_config_marlin
    decode_down = os.environ.get('WELM_MOE_DOWN128') == '1'
    down_limit = int(os.environ.get('WELM_MOE_DOWN128_MAX_ROWS', '24')) if decode_down else 24
    if not 4 <= down_limit <= 24:
        raise ValueError('WELM_MOE_DOWN128_MAX_ROWS must be between 4 and 24')

    @functools.wraps(original_sum)
    def sum_config(M, topk, N):
        if topk == 11 and N == 2048 and 8 <= M < 32:
            return {'BLOCK_SIZE': 512, 'num_warps': 4}
        return original_sum(M, topk, N)

    @functools.wraps(original_gemm)
    def gemm_config(w1_shape, w2_shape, top_k, dtype, M, *args, **kwargs):
        original_rows = mirror_prefill_rows.get()
        if original_rows is not None:
            M = original_rows
            if not getattr(gemm_config, '_mirror_logged', False):
                gemm_config._mirror_logged = True
                logging.getLogger(__name__).info('WeLM mirror prefill tiles active: rows=%d', M)
        choice = original_gemm(w1_shape, w2_shape, top_k, dtype, M, *args, **kwargs)
        if (decode_down and 4 <= M <= down_limit and kwargs.get('is_bottom') and top_k == 11
                and dtype == 'fp8_w8a8' and kwargs.get('block_shape') is None
                and w2_shape == (513, 2048, 256) and w1_shape == (513, 512, 2048)
                and choice['MODE'] == 20001102 and choice['BLOCK_SIZE_M'] == 16):
            if not getattr(gemm_config, '_down_logged', False):
                gemm_config._down_logged = True
                logging.getLogger(__name__).info('WeLM GEMM2 BN128 active: rows=%d limit=%d', M, down_limit)
            return dict(choice, MODE=20001101)
        if (13056 <= M < 19968 and top_k == 11 and dtype == 'fp8_w8a8'
                and w2_shape == (513, 2048, 256) and w1_shape == (513, 512, 2048)
                and kwargs.get('block_shape') is None and choice['MODE'] == 11316101):
            return dict(choice, MODE=11308101, BLOCK_SIZE_M=128)
        return choice

    fused_moe.get_moe_sum_config = sum_config
    module.try_get_optimal_moe_config_marlin = gemm_config
    logging.getLogger(__name__).info('WeLM MoE tiles: sum11=512x4, GEMM1 BM128 in [13056,19968)')
