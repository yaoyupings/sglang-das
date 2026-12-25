"""HIP split-KV decode attention for WeLM (gfx938 mmac), see welm_hip_dec.hip.

Same contract as welmv4_fast_op.welm_decode_attention for D=256, PAGE=64,
G<=16, bf16 or fp8 e4m3 KV. fp8 KV uses the cooperative fp8-mmac partial kernel
(mode 3, q and P split into fp8 hi/lo); partials are merged by a HIP reduce kernel.

libwelm_hip_dec.so is not tracked (git-ignored); build it on the target machine with
`bash welm_hip_dec_build.sh` (needs /opt/dtk hipcc; builds gfx938 + gfx936).
On gfx936 only bf16 KV works: the fp8 kernels need gfx938 and their launches return -2."""
import ctypes, os
from functools import lru_cache
import torch, triton

_LIB = None
_SWA_LIB = None
_SWA_PATH = os.environ.get('WELM_DEC_SWA_LIB')
_FULL_LIB = None
_FULL_PATH = os.environ.get('WELM_DEC_FULL_LIB')
_PAIR_PATH = os.environ.get('WELM_VERIFY_PAIR_LIB')
_LOG2E = 1.4426950408889634
_P, _I, _L = ctypes.c_void_p, ctypes.c_int, ctypes.c_long


def _lib():
    global _LIB
    if _LIB is None:
        from sglang.srt.welm.assets import library_path
        so = library_path('libwelm_hip_dec.so', __file__)
        if not os.path.exists(so):
            raise RuntimeError(f"{so} not found: WELM_HIP_DEC is set, run `bash welm_hip_dec_build.sh` in {os.path.dirname(so)}")
        _LIB = ctypes.CDLL(so)
        _LIB.welm_dec_partial_launch.restype = ctypes.c_int
        _LIB.welm_dec_reduce_launch.restype = ctypes.c_int
        _LIB.welm_pfx_partial_launch.restype = ctypes.c_int
        if hasattr(_LIB, "welm_pfx_partial_launch_v2"):
            _LIB.welm_pfx_partial_launch_v2.restype = ctypes.c_int
    return _LIB


def supported(q, k_cache, v_cache):
    B, H, D = q.shape
    KVH, PAGE = k_cache.shape[1], k_cache.shape[2]
    return (D == 256 and PAGE == 64 and H % KVH == 0 and H // KVH <= 16
            and q.stride(2) == 1 and k_cache.stride(3) == 1 and v_cache.stride(3) == 1
            and k_cache.dtype in (torch.bfloat16, torch.float8_e4m3fn, torch.uint8))


@lru_cache(maxsize=1)
def _pair_library():
    library = ctypes.CDLL(_PAIR_PATH)
    print('WeLM paired verify full attention', _PAIR_PATH, flush=True)
    return library


def hip_decode(q, k_cache, v_cache, block_table, seq_lens, softmax_scale, max_context_len,
               sinks=None, out=None, window_left=-1, kv_scales=None, cp=None, block_s=32, gate=None,
               verify_pair=False):
    """gate (B, H), stride(1) == 1: also apply out *= sigmoid(gate) (sigmoid_mul_strided_)."""
    from sglang.srt.layers.welmv4_fast_op import _welm_dec_attn_reduce_kernel
    B, H, D = q.shape
    KVH, PAGE = k_cache.shape[1], k_cache.shape[2]
    G = H // KVH
    ks, vs = kv_scales if kv_scales is not None else (1.0, 1.0)
    kv8 = k_cache.dtype in (torch.float8_e4m3fn, torch.uint8)
    f8 = 1.0
    if kv8:
        k_cache, v_cache = k_cache.view(torch.uint8), v_cache.view(torch.uint8)
    if cp is None:
        configured_cp = int(os.environ.get("WELM_DEC_CP", "0"))
        cp = configured_cp if configured_cp in (1, 2, 4, 8) else (4 if window_left >= 0 else 8)
    max_splits = triton.cdiv(max_context_len, cp * PAGE)
    gs = min(max_splits, triton.cdiv(window_left + 1, cp * PAGE) + 1) if window_left >= 0 else max_splits
    mid_o = torch.empty((B, H, gs, D), dtype=torch.float32, device=q.device)
    mid_lse = torch.empty((B, H, gs), dtype=torch.float32, device=q.device)
    if out is None:
        out = torch.empty_like(q)
    global _SWA_LIB, _FULL_LIB
    if _SWA_PATH and kv8 and window_left == 511 and cp == 4:
        if _SWA_LIB is None:
            _SWA_LIB = ctypes.CDLL(_SWA_PATH)
            print('WeLM decode SWA active', _SWA_PATH, flush=True)
        library = _SWA_LIB
    elif _FULL_PATH and kv8 and window_left == -1 and cp == 8:
        if _FULL_LIB is None:
            _FULL_LIB = ctypes.CDLL(_FULL_PATH)
            print('WeLM decode full active', _FULL_PATH, flush=True)
        library = _FULL_LIB
    else:
        library = _lib()
    partial = library.welm_dec_partial_launch
    query_ptr = q.data_ptr()
    if (verify_pair and _PAIR_PATH and kv8 and window_left == -1 and cp == 8 and B >= 32 and B % 2 == 0
            and (KVH, H, D, PAGE) == (1, 12, 256, 64) and q.dtype == torch.bfloat16
            and k_cache.is_contiguous() and v_cache.is_contiguous() and q.stride(-1) == 1
            and block_table.dtype == seq_lens.dtype == torch.int32 and seq_lens.is_contiguous()
            and block_table.stride(-1) == 1):
        pair = _pair_library()
        packed = torch.empty((B, 516, 4), dtype=torch.int32, device=q.device)
        query_ptr = packed.data_ptr()
        status = pair.welm_pack_query(_P(q.data_ptr()), _P(query_ptr), _I(B), _L(q.stride(0)), _L(q.stride(1)),
                                      _I(KVH), _I(G), ctypes.c_float(softmax_scale * ks * f8 * _LOG2E),
                                      _P(torch.cuda.current_stream().cuda_stream))
        if status:
            raise RuntimeError(f'Paired verify query packing failed: {status}')
        partial = pair.welm_dec_packed_partial_launch
    r = partial(
        _I(3 if kv8 else 0), _I(cp), _I(B * KVH), _I(gs), _P(query_ptr), _P(k_cache.data_ptr()), _P(v_cache.data_ptr()),
        _P(block_table.data_ptr()), _P(seq_lens.data_ptr()), _P(mid_o.data_ptr()), _P(mid_lse.data_ptr()),
        ctypes.c_float(softmax_scale * ks * f8 * _LOG2E),
        _L(q.stride(0)), _L(q.stride(1)), _L(k_cache.stride(0)), _L(k_cache.stride(1)), _L(k_cache.stride(2)),
        _L(v_cache.stride(0)), _L(v_cache.stride(1)), _L(v_cache.stride(2)), _L(block_table.stride(0)),
        _L(mid_o.stride(0)), _L(mid_o.stride(1)), _L(mid_o.stride(2)), _L(mid_lse.stride(0)), _L(mid_lse.stride(1)),
        _I(KVH), _I(G), _I(window_left), _P(torch.cuda.current_stream().cuda_stream))
    if r != 0:
        raise RuntimeError(f"welm_hip_dec launch failed: {r}")
    if out.dtype == torch.bfloat16 and out.stride(2) == 1:
        sk = 0 if sinks is None else (1 if sinks.dtype == torch.bfloat16 else 2)
        r = library.welm_dec_reduce_launch(
            _I(B), _I(H), _P(mid_o.data_ptr()), _P(mid_lse.data_ptr()), _P(seq_lens.data_ptr()),
            _P(sinks.data_ptr() if sinks is not None else 0), _I(sk), _P(out.data_ptr()),
            _L(mid_o.stride(0)), _L(mid_o.stride(1)), _L(mid_o.stride(2)), _L(mid_lse.stride(0)), _L(mid_lse.stride(1)),
            _L(out.stride(0)), _L(out.stride(1)), _I(cp * PAGE), _I(window_left), ctypes.c_float(vs * f8),
            _P(gate.data_ptr() if gate is not None else 0), _L(gate.stride(0) if gate is not None else 0),
            _P(torch.cuda.current_stream().cuda_stream))
        if r != 0:
            raise RuntimeError(f"welm_hip_dec reduce launch failed: {r}")
        return out
    _welm_dec_attn_reduce_kernel[(B, H)](
        mid_o, mid_lse, seq_lens, sinks if sinks is not None else mid_lse, out,
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_lse.stride(0), mid_lse.stride(1),
        out.stride(0), out.stride(1),
        D=D, PAGE=PAGE, CHUNK_PAGES=cp, BLOCK_S=block_s, HAS_SINK=sinks is not None,
        WINDOW_LEFT=window_left, v_scale=vs * f8, num_warps=4)
    if gate is not None:
        from sglang.srt.layers.welmv4_fast_op import sigmoid_mul_strided_

        sigmoid_mul_strided_(gate, out.view(B, H * D), H)
    return out


@lru_cache(maxsize=1)
def _prefix_launch():
    path = os.environ.get('WELM_DEC_PREFIX_LIB')
    library = ctypes.CDLL(path) if path else _lib()
    private_storage = getattr(library, 'welm_pfx_private_q_lds', None)
    if os.environ.get('WELM_PFX_V2', '1') != '0' and private_storage and private_storage() == 1:
        launcher = library.welm_pfx_partial_launch_v2
    else:
        launcher = library.welm_pfx_partial_launch
    launcher.restype = ctypes.c_int
    print('WeLM prefix attention:', launcher.__name__, library._name, flush=True)
    return launcher


def hip_prefix(q, k_cache, v_cache, block_table, seqused_k, cu_seqlens_q, max_seqlen_q, softmax_scale,
               sinks=None, out=None, kv_scales=None, num_splits=None):
    """fp8 KV drop-in for welmv4_fast_op.welm_prefix_attention (fp8-mmac partial,
    Triton _welm_pfx_attn_reduce_kernel)."""
    from sglang.srt.layers.welmv4_fast_op import _welm_pfx_attn_reduce_kernel
    total_q, H, D = q.shape
    ks, vs = kv_scales if kv_scales is not None else (1.0, 1.0)
    k8, v8 = k_cache.view(torch.uint8), v_cache.view(torch.uint8)
    KVH = k8.shape[1]
    G = H // KVH
    bs = cu_seqlens_q.shape[0] - 1
    row_tiles = triton.cdiv(max_seqlen_q * G, 64)
    if num_splits is None:  # B4 x 256q L8000: ns1 2.3 ms vs ns32 3.1 ms; small grids want a few splits
        # Verify (n_q*G = 24 rows): measured optimum is ns32 at bs 4-8 and ns16
        # from bs 12 up; 192 targets that (128 gave 16 at bs 8 and 8 at bs 16,
        # both ~8% slower).  Reduce aranges NUM_SPLITS, so keep it a power of 2.
        num_splits = min(32, triton.next_power_of_2(triton.cdiv(192, bs * KVH * row_tiles)))
    mid_o = torch.empty((total_q, H, num_splits, D), dtype=torch.float32, device=q.device)
    mid_lse = torch.empty((total_q, H, num_splits), dtype=torch.float32, device=q.device)
    if out is None:
        out = torch.empty_like(q)
    _launch = _prefix_launch()
    r = _launch(
        _I(bs * KVH), _I(row_tiles), _I(num_splits), _P(q.data_ptr()), _P(k8.data_ptr()), _P(v8.data_ptr()),
        _P(block_table.data_ptr()), _P(seqused_k.data_ptr()), _P(cu_seqlens_q.data_ptr()),
        _P(mid_o.data_ptr()), _P(mid_lse.data_ptr()), ctypes.c_float(softmax_scale * ks * _LOG2E),
        _L(q.stride(0)), _L(q.stride(1)), _L(k8.stride(0)), _L(k8.stride(1)), _L(k8.stride(2)),
        _L(v8.stride(0)), _L(v8.stride(1)), _L(v8.stride(2)), _L(block_table.stride(0)),
        _L(mid_o.stride(0)), _L(mid_o.stride(1)), _L(mid_o.stride(2)), _L(mid_lse.stride(0)), _L(mid_lse.stride(1)),
        _I(KVH), _I(G), _P(torch.cuda.current_stream().cuda_stream))
    if r != 0:
        raise RuntimeError(f"welm_hip_dec prefix launch failed: {r}")
    _welm_pfx_attn_reduce_kernel[(total_q, H)](
        mid_o, mid_lse, sinks if sinks is not None else mid_lse, out,
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_lse.stride(0), mid_lse.stride(1),
        out.stride(0), out.stride(1), D=D, NUM_SPLITS=num_splits, HAS_SINK=sinks is not None, v_scale=vs,
        num_warps=4)
    return out
