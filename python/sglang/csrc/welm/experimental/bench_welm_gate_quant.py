import statistics

import torch
from lightop.quant.fp8 import per_token_quant_fp8
from sglang.srt.layers.welmv4_fast_op import sigmoid_mul_strided_
from sglang.srt.welm.welm_gate_quant import gate_quant


def timed(operation):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for cycle in range(5):
        start.record()
        for iteration in range(12):
            operation()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / 12)
    return round(statistics.median(times), 2)


def bench(rows):
    source = torch.randn(rows, 3072, device='cuda', dtype=torch.bfloat16)
    source[0].zero_()
    gate = torch.randn(rows, 3584, device='cuda', dtype=torch.bfloat16)[:, -12:]
    descale = torch.tensor([0.0317], device='cuda', dtype=torch.bfloat16)
    prefix = rows - 19
    buffer = source.clone()

    def reference():
        torch.mul(source[:prefix], descale, out=buffer[:prefix])
        buffer[prefix:].copy_(source[prefix:])
        sigmoid_mul_strided_(gate, buffer, 12)
        return per_token_quant_fp8(buffer)

    expected, scales = reference()
    print(rows, 'original', timed(reference), flush=True)
    for precise in (True, False):
        for warps in (2, 4, 8):
            def run():
                return gate_quant(gate, source, descale, prefix, precise, warps)
            actual, factors = run()
            different = (actual.view(torch.uint8) != expected.view(torch.uint8)).sum().item()
            if precise and warps == 2:
                assert not different and torch.equal(factors, scales)
            print(rows, precise, warps, 'different', different, (factors != scales).sum().item(),
                  'us', timed(run), flush=True)


if __name__ == '__main__':
    torch.manual_seed(42)
    for rows in (4096, 8717, 15421, 19695, 24512):
        bench(rows)
