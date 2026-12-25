import json
import os
import statistics
import sys

import torch
from lightop.gemm_ops import hipblaslt_w8a8_channelwise_gemm, hipblaslt_w8a8_channelwise_gemm_kme
from lightop.quant.fp8 import per_token_quant_fp8
from sglang.srt.welm.welm_decode_project import pack_weight, project, skinny


def bench(width):
    depth = 3072 if width == 2048 else 2048
    torch.manual_seed(4242)
    weights = torch.randn(16, width, depth, device='cuda', dtype=torch.bfloat16)
    factors = weights.float().abs().amax(-1, keepdim=True) / 448.
    packed = (weights.float() / factors).to(torch.float8_e4m3fn)
    projection_weights = [pack_weight(weight) for weight in packed] if os.getenv('WELM_PREPACK') == '1' else packed
    padding = os.getenv('WELM_BENCH_PAD') == '1'
    padded = {}
    if padding:
        for alignment in (16, 32, 64, 128, 256):
            extra = -width % alignment
            padded[width + extra] = (torch.nn.functional.pad(weights, (0, 0, 0, extra)),
                                     torch.nn.functional.pad(packed.view(torch.uint8), (0, 0, 0, extra)).view(packed.dtype),
                                     torch.nn.functional.pad(factors, (0, 0, 0, extra), value=1.))
    for rows in (16, 24, 32, 8, 4, 48, 64):
        source = torch.randn(rows, depth, device='cuda', dtype=torch.bfloat16)
        output = torch.empty(rows, width, device='cuda', dtype=torch.bfloat16)
        tiles = [(16, 16, 256, 1), (16, 32, 256, 1), (16, 64, 256, 2), (32, 32, 256, 1),
                 (32, 64, 256, 2), (32, 64, 128, 2), (32, 128, 128, 2), (64, 64, 128, 2)]

        if os.getenv('WELM_SKINNY_FP8_LIB'):
            tiles = [(groups, waves) for groups in (1, 2) for waves in (1, 2, 4, 8)]
        if padding:
            tiles = [prefix + str(size) for size in padded for prefix in ('bf', 'fp')]

        def run(kind, index):
            if kind == 'bf16':
                return torch.mm(source, weights[index].T, out=output)
            if padding and kind.startswith('bf'):
                return torch.mm(source, padded[int(kind[2:])][0][index].T)[:, :width]
            inputs, scales = per_token_quant_fp8(source, dtype=torch.float8_e4m3fn)
            if kind == 'vendor' or padding:
                size = width if kind == 'vendor' else int(kind[2:])
                quant, descale = (packed, factors) if kind == 'vendor' else padded[size][1:]
                args = (inputs, quant[index], scales, descale[index], rows, size, depth, 'NT', torch.bfloat16, None)
                try:
                    result = hipblaslt_w8a8_channelwise_gemm(*args)[1]
                except RuntimeError:
                    result = hipblaslt_w8a8_channelwise_gemm_kme(*args)[1]
                result = result.view(rows, size)[:, :width]
                return output.copy_(result) if width == 2048 else result
            kernel = skinny if len(kind) == 2 else project
            return kernel(inputs, projection_weights[index], scales, factors[index], output, kind)

        reference = run('vendor', 0).float()
        original = run('bf16', 0).float()
        graphs = {}
        errors = {}
        for kind in ['bf16', 'vendor', *tiles]:
            actual = run(kind, 0).float()
            target = original if padding and kind.startswith('bf') else reference
            error = ((actual - target).norm() / target.norm()).item()
            if kind != 'bf16' and not error < .001:
                raise ValueError((kind, error))
            errors[str(kind)] = error
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for index in range(len(weights)):
                    run(kind, index)
            graph.replay()
            graphs[str(kind)] = graph
        samples = {key: [] for key in graphs}
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for cycle in range(7):
            for key in (list(graphs) if cycle % 2 else reversed(graphs)):
                begin.record()
                for repeat in range(10):
                    graphs[key].replay()
                end.record()
                end.synchronize()
                samples[key].append(begin.elapsed_time(end) * 1000 / 160)
        times = {key: round(statistics.median(values), 3) for key, values in samples.items()}
        print(json.dumps(dict(width=width, rows=rows, us=times, errors=errors)), flush=True)


if __name__ == '__main__':
    bench(int(sys.argv[1]))
