import os

import torch
import torch.distributed as dist
from aiter import per_token_quant_hip
from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce
from sglang.srt.layers import welm_arn


def main():
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl')
    assert dist.get_world_size() == 2
    group = dist.new_group(backend='gloo')
    device = torch.device('cuda', rank)
    collective = CustomAllreduce(group, device, max_size=4 * 2**20)
    welm_arn.setup(collective)
    assert welm_arn._ST
    pool = collective._pool['input']
    storage = torch._C._construct_storage_from_data_pointer(pool.data_ptr, device, pool.max_size)
    memory = torch.empty(0, dtype=torch.bfloat16, device=device).set_(storage, 0, (pool.max_size // 2,))
    for rows in (1, 8, 15, 16, 24, 32, 48, 64, 128):
        torch.manual_seed(42 + rows)
        residual = torch.randn(rows, 2048, device=device)
        gamma = torch.randn(2048, device=device, dtype=torch.bfloat16)
        torch.manual_seed(100 + rank)
        source = memory[1048576:1048576 + rows * 2048].view(rows, 2048)
        source.normal_()
        source[0].zero_()
        residual[0].zero_()
        packed = torch.empty_like(source, dtype=torch.float8_e4m3fn)
        scales = torch.empty(rows, 1, device=device)
        dist.barrier()
        original = welm_arn.ar_input_norm(source, residual, gamma, 1e-5)
        result = welm_arn.ar_input_norm(source, residual, gamma, 1e-5, (packed, scales))
        for expected, actual in zip(original, result):
            assert torch.equal(expected, actual)
        values = original[0].float()
        expected = values.abs().amax(1, keepdim=True).clamp(min=1e-10) / 448.
        torch.testing.assert_close(scales, expected, rtol=1e-5, atol=0.)
        error = ((packed.float() * scales - values).norm() / values.norm().clamp(min=1e-6)).item()
        assert error < .06 and torch.isfinite(packed.float()).all()
        if rank == 0:
            print('ARN input BF16/FP32 exact, scales checked', rows, error, flush=True)
        torch.manual_seed(79 + rows)
        second = torch.randn_like(gamma)
        baseline = welm_arn.ar_norm_after_attn(source, residual, gamma, second, 1e-5)
        fused = welm_arn.ar_norm_after_attn(source, residual, gamma, second, 1e-5, (packed, scales))
        for expected, actual in zip(baseline, fused):
            assert torch.equal(expected, actual)
        reference, factors = per_token_quant_hip(baseline[0], quant_dtype=torch.float8_e4m3fn)
        actual = packed.float() * scales
        expected = reference.float() * factors
        delta = ((actual - expected).norm() / expected.norm().clamp(min=1e-6)).item()
        mismatch = (packed.view(torch.uint8) != reference.view(torch.uint8)).sum().item()
        if rank == 0:
            print('FP8 comparison', rows, mismatch, (scales != factors).sum().item(), delta, flush=True)
        assert delta < .001 and torch.isfinite(actual).all(), (rows, delta)
        if rank == 0:
            print('ARN MoE BF16/FP32 exact, AITER FP8 error', rows, delta, flush=True)
        dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
