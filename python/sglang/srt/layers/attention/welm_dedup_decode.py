"""Prefix-deduplicated decode attention for WeLM on HCU (legacy KV layout).

Decode rows that share a cached prefix hold the same physical KV pages (radix
cache). Each row's keys are cut into chunks of CHUNK pages; a chunk is
identified by the id of its last valid page (equal page at equal table
position == equal prefix up to it). Rows holding the same chunk are grouped
(up to MB per virtual sequence) into one virtual sequence whose MB query rows
run as the vendor paged kernel's multi-token (mtp) queries, so the chunk's KV
is read once per group. A partial-output build of the vendor kernel
(welm_pa_part.so) writes per partition (normalized out, max, exp_sum); a merge
kernel combines each row's chunks and the attention sink.

Grouping is split into two tiled passes so the row limit is no longer set by
an O(B^2) tile held in registers:

  _dedup_rank_kernel  rank[c, r] = #rows a < r holding the same chunk
  _dedup_map_kernel   owner of r's MB-block = longest row of that block
                      (ties: smallest row index), vid = owner * nc + c

The owner is the *longest* member of the block, so the virtual sequence's
``seq_v`` covers every member and its block-table pages cover every member's
range; members shorter than the owner are clamped in the merge kernel to their
own length. That is what lets the last (partial) chunk be deduplicated at all:
verify rows of one request differ in length by up to K-1 tokens.

Everything is device-side with static shapes (CUDA-graph safe).
"""
import importlib.util
import os

import torch
import triton
import triton.language as tl

def _env_num(name, default, cast):
    """Env override that tolerates an exported-but-empty value.

    Launch scripts in this tree routinely `export VAR=${VAR:-}`-style, and an
    import-time int("") would kill the server on the first decode.
    """
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return cast(raw)
    except ValueError:
        return default


CHUNK = 8      # pages per chunk (512 tokens)
_MB_CAP = _env_num("WELM_DEDUP_MB", 5, int)   # rows/virtual seq, before the fold limit
MAX_B = _env_num("WELM_DEDUP_MAX_B", 512, int)   # dedup row limit
TR = 16        # rows per grouping tile (bounds the pairwise tile registers)


def _plan(H, kvh=1):
    """(MB, NH, PS, maxp) for an [H q-heads, kvh kv-heads] layer.

    The vendor kernel folds the group's MB rows into the head dimension, so the
    folded head count NH = H*MB is what its limits apply to (csrc
    paged_attention.hip): ``NH % kvh == 0``, ``NH <= 64*kvh``, and
    ``partition_size 512`` additionally needs ``NH/kvh <= 15``.

    TP4 (6 q-heads) allows the full MB=5 -- that is the validated config. TP2
    (12 q-heads) still fits 60 <= 64. TP1 (24 q-heads) has to drop to MB=2,
    where dedup stops paying for itself but stays correct.
    """
    mb = max(1, min(_MB_CAP, (64 * kvh) // H))
    nh = mb * H
    ps = 512 if nh <= 15 * kvh else 256
    maxp = (CHUNK * 64 + ps - 1) // ps
    return mb, nh, ps, maxp
# The partial-output workspace is nv * NH * maxp * 256 with nv = B * nc, so it
# scales with the *context* width, not just the batch.  Over budget, prepare()
# returns None and the caller falls back to the plain decode path: raising the
# row limit must never reserve an unbounded buffer.
_WS_BUDGET = int(_env_num("WELM_DEDUP_WS_GB", 4.0, float) * (1 << 30))
_OUT_OFF = 10_000_000   # vendor tmp layout (paged_attention_hip.h)
_MAX_OFF = 5_000_000

_mod = None
_bufs = {}


class _VendorPA:
    @staticmethod
    def pa_partial(*args):
        from flash_attn.flash_attn_interface import flash_attn_cuda

        return flash_attn_cuda.paged_attention_partial(*args)


def _bundled():
    """The partial kernel built from welm_pa_part_src next to this module."""
    from sglang.srt.welm.assets import library_path
    so = os.environ.get('WELM_PA_PART_SO') or library_path('welm_pa_part.so', __file__)
    spec = importlib.util.spec_from_file_location("welm_pa_part", so)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _pa():
    global _mod
    if _mod is None and os.environ.get("WELM_VENDOR_FA", "auto").lower() in ("auto", "1", "true"):
        try:
            from flash_attn.flash_attn_interface import flash_attn_cuda

            if hasattr(flash_attn_cuda, "paged_attention_partial"):
                _mod = _VendorPA
        except Exception:
            pass
    if _mod is None:
        _mod = _bundled()
    return _mod


def available() -> bool:
    try:
        _pa()
        return True
    except Exception:
        return False


_KV_OK = {}


def _probe(mod, dtype, dev):
    # The kernel is compiled for head_size 256 / block 64 only, so the probe
    # has to use the production shape: [num_seqs, mtp, H, D].
    H, D, PAGE, PS = 2, 256, 64, 256
    q = torch.zeros(1, 1, H, D, dtype=torch.bfloat16, device=dev)
    k = torch.zeros(1, 1, PAGE, D, dtype=dtype, device=dev)
    v = torch.zeros(1, 1, D, PAGE, dtype=dtype, device=dev)
    bt = torch.zeros(1, 1, dtype=torch.int32, device=dev)
    sq = torch.full((1,), PAGE, dtype=torch.int32, device=dev)
    mem = torch.zeros((1, 1), dtype=torch.int32, device=dev)
    tmp = torch.zeros(_OUT_OFF + 64, dtype=torch.bfloat16, device=dev)
    mod.pa_partial(tmp, q, k, v, bt, sq, 1, PS, 1, mem)


def kv_dtype_ok(dtype, device=None):
    """Can the installed partial kernel read a KV cache of this dtype?

    The vendor entry point requires ``key_cache.dtype == query.dtype`` and its
    partial instantiation is built with ``cache_t = scalar_t`` (the query
    dtype), so bf16/fp16 always work there and an fp8 cache is rejected. The
    bundled welm_pa_part.so instantiates cache_t from the tensor instead, so
    fall through to it per dtype and stay on it once it answers.

    Every rejection is a TORCH_CHECK raised before the first kernel launch, so
    a failed probe leaves no state behind.
    """
    if dtype in _KV_OK:
        return _KV_OK[dtype]
    if dtype in (torch.bfloat16, torch.float16):
        _KV_OK[dtype] = True
        return True
    global _mod
    dev = device or torch.device("cuda", torch.cuda.current_device())
    ok, last = False, None
    for cand in (_pa(), _bundled()):
        try:
            _probe(cand, dtype, dev)
            _mod = cand
            ok = True
            break
        except Exception as e:
            last = e
    if not ok and os.environ.get("WELM_DEDUP_DEBUG"):
        print(f"WELM_DEDUP_DEBUG kv_dtype {dtype} unsupported: "
              f"{type(last).__name__}: {str(last)[:120]}", flush=True)
    _KV_OK[dtype] = ok
    return ok


# Mixed steps call these with arbitrary row counts and row-sliced tensors;
# without do_not_specialize every new B / alignment combo JIT-compiles
# (~1.6 s stall) at serving time.
@triton.jit(do_not_specialize=["BT", "SEQK", "RANK", "B", "stride_bt", "stride_rk"])
def _dedup_rank_kernel(
    BT, SEQK, RANK, B, stride_bt, stride_rk,
    CHUNK: tl.constexpr, PAGE: tl.constexpr, B_PAD: tl.constexpr, TR: tl.constexpr,
):
    c = tl.program_id(0)
    t = tl.program_id(1)
    CT: tl.constexpr = CHUNK * PAGE
    lo = c * CT
    # every row's chunk key for this chunk position
    rall = tl.arange(0, B_PAD)
    in_all = rall < B
    lens_all = tl.load(SEQK + rall, mask=in_all, other=0)
    has_all = in_all & (lo < lens_all)
    clen_all = tl.where(has_all, tl.minimum(lens_all - lo, CT), 0)
    pidx_all = tl.where(has_all, c * CHUNK + tl.cdiv(clen_all, PAGE) - 1, 0)
    key_all = tl.load(BT + rall * stride_bt + pidx_all, mask=has_all, other=0)
    key_all = tl.where(has_all, key_all, -1 - rall)
    # this tile's rows
    r = t * TR + tl.arange(0, TR)
    in_t = r < B
    lens_t = tl.load(SEQK + r, mask=in_t, other=0)
    has_t = in_t & (lo < lens_t)
    clen_t = tl.where(has_t, tl.minimum(lens_t - lo, CT), 0)
    pidx_t = tl.where(has_t, c * CHUNK + tl.cdiv(clen_t, PAGE) - 1, 0)
    key_t = tl.load(BT + r * stride_bt + pidx_t, mask=has_t, other=0)
    key_t = tl.where(has_t, key_t, -1 - r)
    # rank within the key group, by row index
    E = (key_t[:, None] == key_all[None, :]) & has_t[:, None] & has_all[None, :]
    rank = tl.sum((E & (rall[None, :] < r[:, None])).to(tl.int32), axis=1)
    tl.store(RANK + c * stride_rk + r, rank, mask=in_t)


@triton.jit(do_not_specialize=["BT", "SEQK", "RANK", "BT_V", "SEQ_V", "MEM_V", "MAP",
                               "B", "NC", "stride_bt", "stride_rk", "stride_map"])
def _dedup_map_kernel(
    BT, SEQK, RANK, BT_V, SEQ_V, MEM_V, MAP, B, NC,
    stride_bt, stride_rk, stride_map,
    CHUNK: tl.constexpr, PAGE: tl.constexpr, MB: tl.constexpr,
    B_PAD: tl.constexpr, MB_PAD: tl.constexpr, TR: tl.constexpr,
):
    c = tl.program_id(0)
    t = tl.program_id(1)
    CT: tl.constexpr = CHUNK * PAGE
    lo = c * CT
    rall = tl.arange(0, B_PAD)
    in_all = rall < B
    lens_all = tl.load(SEQK + rall, mask=in_all, other=0)
    has_all = in_all & (lo < lens_all)
    clen_all = tl.where(has_all, tl.minimum(lens_all - lo, CT), 0)
    pidx_all = tl.where(has_all, c * CHUNK + tl.cdiv(clen_all, PAGE) - 1, 0)
    key_all = tl.load(BT + rall * stride_bt + pidx_all, mask=has_all, other=0)
    key_all = tl.where(has_all, key_all, -1 - rall)
    rank_all = tl.load(RANK + c * stride_rk + rall, mask=in_all, other=0)
    blk_all = rank_all // MB

    r = t * TR + tl.arange(0, TR)
    in_t = r < B
    lens_t = tl.load(SEQK + r, mask=in_t, other=0)
    has_t = in_t & (lo < lens_t)
    clen_t = tl.where(has_t, tl.minimum(lens_t - lo, CT), 0)
    pidx_t = tl.where(has_t, c * CHUNK + tl.cdiv(clen_t, PAGE) - 1, 0)
    key_t = tl.load(BT + r * stride_bt + pidx_t, mask=has_t, other=0)
    key_t = tl.where(has_t, key_t, -1 - r)
    rank_t = tl.load(RANK + c * stride_rk + r, mask=in_t, other=0)
    blk_t = rank_t // MB

    # owner = the longest row of this MB-block (its pages cover every member)
    E = (key_t[:, None] == key_all[None, :]) & has_t[:, None] & has_all[None, :]
    same = E & (blk_all[None, :] == blk_t[:, None])
    mx = tl.max(tl.where(same, clen_all[None, :], -1), axis=1)
    pick = same & (clen_all[None, :] == mx[:, None])
    owner = tl.min(tl.where(pick, rall[None, :], B_PAD), axis=1)

    vid = owner * NC + c
    slot = rank_t % MB
    mp = tl.where(has_t, vid * MB + slot, -1)
    tl.store(MAP + r * stride_map + c, mp, mask=in_t)
    tl.store(MEM_V + mp, r, mask=has_t)

    is_owner = has_t & (owner == r)
    tl.store(SEQ_V + vid, mx, mask=is_owner)
    # clear this block's unused slots every forward: a stale non-negative
    # member index from an earlier, larger batch would be an out-of-range q row
    ncnt = tl.sum(same.to(tl.int32), axis=1)
    j = tl.arange(0, MB_PAD)
    tl.store(MEM_V + vid[:, None] * MB + j[None, :], -1,
             mask=is_owner[:, None] & (j[None, :] >= ncnt[:, None]) & (j[None, :] < MB))
    pg = tl.arange(0, CHUNK)
    rows = tl.load(BT + r[:, None] * stride_bt + c * CHUNK + pg[None, :],
                   mask=is_owner[:, None], other=0)
    tl.store(BT_V + vid[:, None] * CHUNK + pg[None, :], rows, mask=is_owner[:, None])


@triton.jit(do_not_specialize=["SEQK", "SINKS", "OUT", "stride_ob"])
def _dedup_merge_kernel(
    BUF_F, BUF_H, MAP, SEQ_V, SEQK, SINKS, OUT,
    stride_map, stride_ob, stride_oh,
    H: tl.constexpr, D: tl.constexpr, CT: tl.constexpr, PS: tl.constexpr,
    MAXP: tl.constexpr, MB: tl.constexpr, NC_BLOCK: tl.constexpr, HAS_SINK: tl.constexpr,
    MAX_OFF_F: tl.constexpr, OUT_OFF: tl.constexpr, DB: tl.constexpr,
):
    r = tl.program_id(0)
    h = tl.program_id(1)
    NH: tl.constexpr = MB * H
    L = tl.load(SEQK + r)
    nch = tl.cdiv(L, CT)
    offs_d = tl.program_id(2) * DB + tl.arange(0, DB)
    e = tl.arange(0, NC_BLOCK * MAXP)
    m_run = tl.full((), float("-inf"), tl.float32)
    den = tl.zeros((), tl.float32)
    acc = tl.zeros([DB], tl.float32)
    for c0 in range(0, nch, NC_BLOCK):
        c = c0 + e // MAXP
        p = e % MAXP
        okc = c < nch
        idx = tl.load(MAP + r * stride_map + c, mask=okc, other=0)
        vid = idx // MB
        slot = idx % MB
        Lv = tl.load(SEQ_V + vid, mask=okc, other=0)
        # A member may be shorter than its virtual sequence (verify rows of one
        # request differ by up to K-1 tokens, and the owner is the longest), so
        # never pull partitions past this row's own chunk length.
        Lv = tl.minimum(Lv, tl.maximum(L - c * CT, 0))
        ok = okc & (p < tl.cdiv(Lv, PS))
        off = (vid.to(tl.int64) * NH + slot * H + h) * MAXP + p
        mx = tl.load(BUF_F + MAX_OFF_F + off, mask=ok, other=float("-inf"))
        es = tl.load(BUF_F + off, mask=ok, other=0.0)
        m_new = tl.maximum(m_run, tl.max(mx, 0))
        a = tl.exp2(m_run - m_new)
        w = es * tl.exp2(mx - m_new)
        w = tl.where(ok, w, 0.0)
        o = tl.load(BUF_H + OUT_OFF + off[:, None] * D + offs_d[None, :], mask=ok[:, None], other=0.0).to(tl.float32)
        acc = acc * a + tl.sum(o * w[:, None], 0)
        den = den * a + tl.sum(w, 0)
        m_run = m_new
    if HAS_SINK:
        s = tl.load(SINKS + h).to(tl.float32) * 1.4426950408889634
        m_new = tl.maximum(m_run, s)
        a = tl.exp2(m_run - m_new)
        acc = acc * a
        den = den * a + tl.exp2(s - m_new)
    tl.store(OUT + r * stride_ob + h * stride_oh + offs_d, (acc / den).to(OUT.dtype.element_ty))


_tmp = {}


def _shared_tmp(device, numel):
    """One partial-output workspace per device, sized for the largest batch
    (only one forward runs at a time; every batch size reuses it)."""
    t = _tmp.get(device)
    if t is None or t.numel() < numel:
        # Floor kept at the historical 64-row size: raising MAX_B must not
        # reserve a batch-sized workspace for every small batch.
        need = max(numel, _OUT_OFF + 64 * 64 * _MB_CAP * 6 * 2 * 256)
        t = torch.empty(need, dtype=torch.bfloat16, device=device)
        _tmp[device] = t
    return t


def _get_bufs(device, B, nc, H, kvh=1):
    key = (device, B, nc, H, kvh)
    b = _bufs.get(key)
    if b is None:
        mb, nh, ps, maxp = _plan(H, kvh)
        nv = B * nc
        b = dict(
            rank=torch.zeros((nc, B), dtype=torch.int32, device=device),
            bt_v=torch.zeros((nv, CHUNK), dtype=torch.int32, device=device),
            seq_v=torch.zeros(nv, dtype=torch.int32, device=device),
            mem_v=torch.full((nv, mb), -1, dtype=torch.int32, device=device),
            map=torch.zeros((B, nc), dtype=torch.int32, device=device),
            tmp=_shared_tmp(device, _OUT_OFF + nv * nh * maxp * 256),
            PS=ps, maxp=maxp, nv=nv, mb=mb,
        )
        _bufs[key] = b
    return b


def _workspace_bytes(B, nc, H, kvh=1):
    mb, nh, ps, maxp = _plan(H, kvh)
    return (B * nc * nh * maxp * 256 + _OUT_OFF) * 2


_ws_note = None


def prepare(block_table, seq_lens, max_context_len, page_size, B, H=6, kvh=1):
    """Group the batch's chunks into virtual sequences (once per forward).

    Returns None when the partial-output workspace for this (rows, context
    width) would exceed the budget; the caller then takes the plain decode
    path.  That keeps a large row limit from reserving an unbounded buffer.
    """
    global _ws_note
    CT = CHUNK * page_size
    nc = triton.cdiv(max_context_len, CT)
    nb = _workspace_bytes(B, nc, H, kvh)
    if nb > _WS_BUDGET:
        if _ws_note != (B, nc) and os.environ.get("WELM_DEDUP_DEBUG"):
            _ws_note = (B, nc)
            print(f"WELM_DEDUP_DEBUG ws_skip B={B} nc={nc} "
                  f"need={nb / 2**30:.2f}GiB budget={_WS_BUDGET / 2**30:.2f}GiB",
                  flush=True)
        return None
    b = _get_bufs(block_table.device, B, nc, H, kvh)
    b_pad = max(16, triton.next_power_of_2(B))
    grid = (nc, triton.cdiv(B, TR))
    _dedup_rank_kernel[grid](
        block_table, seq_lens, b["rank"], B, block_table.stride(0), b["rank"].stride(0),
        CHUNK=CHUNK, PAGE=page_size, B_PAD=b_pad, TR=TR, num_warps=4,
    )
    _dedup_map_kernel[grid](
        block_table, seq_lens, b["rank"], b["bt_v"], b["seq_v"], b["mem_v"], b["map"],
        B, nc, block_table.stride(0), b["rank"].stride(0), b["map"].stride(0),
        CHUNK=CHUNK, PAGE=page_size, MB=b["mb"], B_PAD=b_pad,
        MB_PAD=triton.next_power_of_2(b["mb"]), TR=TR, num_warps=4,
    )
    return b


def get_prepared(max_context_len, page_size, B, device, H=6, kvh=1):
    """Buffers grouped by prepare() earlier in this forward."""
    return _get_bufs(device, B, triton.cdiv(max_context_len, CHUNK * page_size), H, kvh)


def attend(q, k_cache, v_cache, seq_lens, b, sinks=None, out=None):
    B, H, D = q.shape
    CT = CHUNK * k_cache.shape[2]
    _pa().pa_partial(b["tmp"], q, k_cache, v_cache, b["bt_v"], b["seq_v"], b["mb"],
                     b["PS"], b["maxp"], b["mem_v"])
    if out is None:
        out = torch.empty_like(q)
    DB = 64
    _dedup_merge_kernel[(B, H, D // DB)](
        b["tmp"].view(torch.float32), b["tmp"], b["map"], b["seq_v"], seq_lens,
        sinks if sinks is not None else seq_lens, out,
        b["map"].stride(0), out.stride(0), out.stride(1),
        H=H, D=D, CT=CT, PS=b["PS"], MAXP=b["maxp"], MB=b["mb"], NC_BLOCK=16,
        HAS_SINK=sinks is not None, MAX_OFF_F=_MAX_OFF // 2, OUT_OFF=_OUT_OFF, DB=DB,
        num_warps=2,
    )
    return out


def welm_dedup_decode_attention(q, k_cache, v_cache, block_table, seq_lens, max_context_len,
                                sinks=None, out=None):
    """q [B, H, D=256] (pre-scaled to the default 1/sqrt(D)) -> out [B, H, D]."""
    H, kvh = q.shape[1], k_cache.shape[1]
    b = prepare(block_table, seq_lens, max_context_len, k_cache.shape[2], q.shape[0], H, kvh)
    return attend(q, k_cache, v_cache, seq_lens, b, sinks=sinks, out=out)
