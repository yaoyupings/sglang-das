import ctypes
import statistics
import sys

import torch
from sglang.srt.layers import welm_hip_dec, welmv4_fast_op


class PackedQuery:
    def __init__(self, library):
        self.library = library
        self.welm_dec_reduce_launch = library.welm_dec_reduce_launch

    def welm_dec_partial_launch(self, *args):
        count = args[2]
        if args[0].value != 3:
            raise ValueError('Packed query requires FP8 cooperative attention')
        packed = torch.empty((count.value, 516, 4), dtype=torch.int32, device='cuda')
        pointer = ctypes.c_void_p(packed.data_ptr())
        status = self.library.welm_pack_query(args[4], pointer, count, args[12], args[13],
                                              args[26], args[27], args[11], args[-1])
        if status:
            raise RuntimeError(f'Query packing failed: {status}')
        return self.library.welm_dec_packed_partial_launch(*args[:4], pointer, *args[5:])


def compare(candidates, repeats, strict=False):
    graphs = {}
    samples = {}
    reference = None
    for name, operation in candidates.items():
        operation()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = operation()
        graph.replay()
        if reference is None:
            reference = tuple(value.clone() for value in result)
        if strict and not all(torch.equal(value.view(torch.uint8), expected.view(torch.uint8))
                              for value, expected in zip(result, reference, strict=True)):
            raise AssertionError(f'{name}: decode output differs from reference')
        differences = [(value != expected).sum().item() for value, expected in zip(result, reference)]
        if any(differences):
            print(name, 'differences', differences, flush=True)
        graphs[name] = graph
        samples[name] = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for cycle in range(8):
        for name in (list(graphs) if cycle % 2 else reversed(graphs)):
            start.record()
            for repeat in range(repeats):
                graphs[name].replay()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000 / repeats)
    print({name: round(statistics.median(times), 2) for name, times in samples.items()}, flush=True)


def random_tensor(*shape):
    return torch.randn(shape, device='cuda', dtype=torch.bfloat16)


def verify_decode_layouts(libraries):
    lengths = torch.tensor([1, 63, 64, 65, 511, 512, 513, 2049, 32769], device='cuda', dtype=torch.int32)
    batch = len(lengths)
    pages = 513
    count = batch * pages
    table = torch.randperm(count, device='cuda').int().view(batch, pages)
    table = torch.nn.functional.pad(table, (0, 3))[:, :pages]
    checks = 0
    for groups, padding in ((1, 0), (1, 16), (2, 0)):
        keys = random_tensor(count, groups, 64, 256 + padding).to(torch.float8_e4m3fn)[..., :256]
        values = random_tensor(count, groups, 256, 64 + padding).to(torch.float8_e4m3fn)[..., :64]
        query = random_tensor(batch, 12, 256)
        query[0].zero_()
        for chunk in (1, 2, 4, 8):
            for window in (-1, 511):
                gate = random_tensor(batch, 32)[:, :12] if chunk >= 4 else None
                sinks = random_tensor(12).float() if chunk % 4 == 0 else None
                reference = None
                for name, library in libraries.items():
                    welm_hip_dec._LIB = library
                    result = welm_hip_dec.hip_decode(query, keys, values, table, lengths, 0.0625,
                        32769, sinks=sinks, window_left=window, kv_scales=(0.7, 1.3), gate=gate, cp=chunk)
                    if reference is None:
                        reference = result
                        if not reference.isfinite().all():
                            raise AssertionError('Non-finite reference')
                    elif not torch.equal(result.view(torch.uint8), reference.view(torch.uint8)):
                        raise AssertionError((name, groups, padding, chunk, window))
                checks += 1
    print('exact layouts', checks, flush=True)


def decode(libraries, batch, length, window, mixed=False):
    pages = (length + 63) // 64
    count = batch * pages
    table = torch.randperm(count, device='cuda').int().view(batch, pages)
    if mixed:
        lengths = torch.linspace(1, length, batch, device='cuda').int()
        lengths = lengths[torch.randperm(batch, device='cuda')]
    else:
        lengths = torch.randint(length * 3 // 4, length + 1, (batch,), device='cuda', dtype=torch.int32)
        lengths[0] = length
    keys = random_tensor(count, 1, 64, 256).to(torch.float8_e4m3fn)
    values = random_tensor(count, 1, 256, 64).to(torch.float8_e4m3fn)
    query = random_tensor(batch, 12, 256)
    sinks = random_tensor(12)
    gate = random_tensor(batch, 2048)[:, :12]

    def run(library):
        welm_hip_dec._LIB = library
        return (welm_hip_dec.hip_decode(query, keys, values, table, lengths, 0.0625, length,
                sinks=sinks, window_left=window, kv_scales=(0.7, 1.3), gate=gate),)

    print(batch, 'mixed' if mixed else length, window, end=' ')
    compare({name: lambda library=library: run(library) for name, library in libraries.items()}, 100, strict=True)


def tiles(batch):
    inputs = random_tensor(batch, 2048)
    weights = random_tensor(512, 2048) * 0.02
    split = 16 if batch <= 16 else 8 if batch <= 64 else 1

    def run(rows, columns, depth, warps):
        partials = torch.empty((split, batch, 512), device='cuda')
        grid = (512 // columns, split, (batch + rows - 1) // rows)
        welmv4_fast_op._welm_router_splitk_kernel[grid](
            inputs, weights, partials, batch, 512, 2048, 2048, split, rows, columns, depth,
            num_warps=warps)
        return (partials,)

    if batch <= 64:
        configs = [(16, 32, 128, 1), (16, 64, 64, 1), (16, 32, 64, 1), (16, 64, 128, 1),
                   (32, 32, 128, 1), (32, 64, 64, 1), (32, 64, 128, 2), (32, 32, 64, 1)]
        if split == 8:
            configs[0], configs[1] = configs[1], configs[0]
    else:
        configs = [(128, 128, 64, 4), (128, 128, 128, 4), (256, 128, 64, 4), (128, 256, 64, 4),
                   (128, 128, 32, 4), (128, 64, 64, 2), (64, 128, 64, 2), (128, 128, 64, 8)]
    print(batch, end=' ')
    compare({str(config): lambda config=config: run(*config) for config in configs}, 100 if batch <= 64 else 12)


def router(batch):
    inputs = random_tensor(batch, 2048)
    weights = random_tensor(512, 2048) * 0.02
    bias = torch.randn(512, device='cuda') * 0.01

    def run(threshold):
        welmv4_fast_op._WELM_ROUTER_BLAS_MIN_M = threshold
        return welmv4_fast_op.welm_fast_router_topk(inputs, weights, bias, 10, True, 512)

    print(batch, end=' ')
    compare({'original': lambda: run(1000000), 'blas': lambda: run(1)}, 25)


if __name__ == '__main__':
    torch.manual_seed(42)
    if sys.argv[1] == 'tiles':
        for batch in (14, 16, 18, 20, 24, 32, 8192, 9203, 14336, 17013, 18432, 19695, 24512):
            tiles(batch)
    elif sys.argv[1] == 'router':
        for batch in (4096, 8192, 9203, 14336, 17013, 18432, 19695, 24512):
            router(batch)
    else:
        if welm_hip_dec._SWA_PATH or welm_hip_dec._FULL_PATH:
            raise RuntimeError('Unset decode library overrides for direct comparisons')
        libraries = {'original': welm_hip_dec._lib()}
        layouts = sys.argv[1] == '--layouts'
        for path in sys.argv[2 if layouts else 1:]:
            library = ctypes.CDLL(path)
            libraries[path.split('/')[-2]] = PackedQuery(library) if hasattr(library, 'welm_pack_query') else library
        if layouts:
            if len(libraries) < 2:
                raise ValueError('Expected at least one candidate library')
            verify_decode_layouts(libraries)
            raise SystemExit(0)
        for batch in (8, 12, 14, 16, 18, 20, 22, 24, 32):
            for window in (-1, 511):
                decode(libraries, batch, 20109, window)
        for length in (1, 63, 64, 65, 511, 512, 513, 4096, 8193, 32769, 36864):
            for window in (-1, 511):
                decode(libraries, 16, length, window)
        for batch in (12, 16, 20, 24, 32):
            for window in (-1, 511):
                decode(libraries, batch, 36864, window, mixed=True)
