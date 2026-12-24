"""WeLM-v4.5 dspark v27.2 draft ("dense_front", anchor-SWA, Markov head).

Port of the customer's standalone reference (`modeling_draft.py` in the
welm45-dspark-v27.2 release) onto the sglang DSPARK runtime.  It differs from
the stock `DSparkDraftModel` (models/dspark.py + models/dflash.py) in seven ways,
all of which change the numbers:

  1. attention sink per head, folded into the softmax denominator;
  2. RMSNorm on the attention output *after* o_proj (o_norm);
  3. no q_norm (only k_norm);
  4. softmax scale carries the YaRN mscale squared: d^-0.5 * (0.1 ln f + 1)^2;
  5. RoPE covers only the trailing `qk_rope_head_dim` lanes, with the
     reference's own YaRN frequencies and no mscale on cos/sin;
  6. slot 0 of each block is eh_proj(cat(e_norm(e_bonus), h_norm(h_anchor)))
     where e_bonus is the over-encoding-blended input of the bonus token and
     h_anchor is the target's pre-final-norm hidden at the anchor position;
  7. anchor-SWA: every query slot of a block sees the same context window
     [anchor - swa + 1, anchor] plus the whole block (non-causal inside it).

The block attention is computed here directly (gather the context K/V from the
draft pool + the block's own K/V, dense softmax with sink).  It never goes
through the attention backend, so the backend's per-query sliding window and
causal mask cannot leak in, and it is CUDA-graph safe (static shapes, no host
syncs).

Context features come from the target (welmv4.set_dspark_layers_to_capture):
  [ e (input to layer 0, OE-blended), out(9), out(17), out(25), out(32), prenorm ]
each `hidden_size` wide.  The first five feed fc (= reference main_proj); the
last is stored per request as h_anchor.
"""

from __future__ import annotations

import logging
import math
import os
from types import SimpleNamespace
from typing import Iterable, Optional, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import nn

from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.dflash import DFlashDraftModel
from sglang.srt.models.dspark import DSparkDraftMixin
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import add_prefix

logger = logging.getLogger(__name__)

# Debug: WELM_DSPARK_DUMP=<dir> saves the first WELM_DSPARK_DUMP_N injections and
# block forwards (TP rank 0, eager only -- run with --disable-cuda-graph) for the
# online parity check against the customer's reference code.
_DUMP_DIR = os.environ.get("WELM_DSPARK_DUMP", "")
_DUMP_N = int(os.environ.get("WELM_DSPARK_DUMP_N", "4"))
_DUMP_MIN_ROWS = int(os.environ.get("WELM_DSPARK_DUMP_MIN_ROWS", "0"))
_dump_counts = {}
_dump_armed = [_DUMP_MIN_ROWS <= 0]


def _dump(kind: str, **tensors) -> None:
    if not _DUMP_DIR or torch.cuda.is_current_stream_capturing():
        return
    if int(get_parallel().tp_rank) != 0:
        return
    if not _dump_armed[0]:
        # Skip warmup traffic: arm at the first injection of >= MIN_ROWS rows.
        th = tensors.get("target_hidden")
        if kind != "inject" or th is None or th.shape[0] < _DUMP_MIN_ROWS:
            return
        _dump_armed[0] = True
    n = _dump_counts.get(kind, 0)
    if n >= _DUMP_N:
        return
    _dump_counts[kind] = n + 1
    os.makedirs(_DUMP_DIR, exist_ok=True)
    torch.save(
        {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in tensors.items()},
        os.path.join(_DUMP_DIR, f"{kind}_{n}.pt"),
    )

# Number of `hidden_size`-wide features the target hands over per token.
WELM_DSPARK_NUM_CTX_FEATURES = 5  # e, out9, out17, out25, out32  -> fc
WELM_DSPARK_NUM_TARGET_FEATURES = 6  # ... + pre-final-norm hidden  -> h_anchor
_DSPARK_ROPE_TABLE = os.environ.get('WELM_DSPARK_ROPE_TABLE') == '1'
_DSPARK_ANCHOR = os.environ.get('WELM_DSPARK_SPARSE_ANCHOR') == '1'


@triton.jit
def _draft_anchor_kernel(hidden, positions, ends, slots, anchors, hidden_stride: tl.constexpr,
                         width: tl.constexpr):
    row = tl.program_id(0)
    if tl.load(positions + row) == tl.load(ends + row):
        destination = tl.load(slots + row).to(tl.int64)
        columns = tl.arange(0, width)
        state = tl.load(hidden + row * hidden_stride + columns)
        tl.store(anchors + destination * width + columns, state.to(tl.bfloat16))


def _draft_anchor_write(hidden, positions, ends, slots, anchors):
    _draft_anchor_kernel[(hidden.shape[0],)](hidden, positions, ends, slots, anchors,
                                            hidden.stride(0), hidden.shape[1], num_warps=2)


def _draft_rope_table(frequencies, capacity):
    positions = torch.arange(capacity, device=frequencies.device, dtype=torch.float64)
    angles = positions[:, None] * frequencies.double()
    return torch.cat((angles.cos(), angles.sin()), dim=1).float()


@triton.jit
def _draft_tail_kernel(states, positions, table, count, capacity, row_stride: tl.constexpr,
                       head_stride: tl.constexpr, pos_stride: tl.constexpr, heads: tl.constexpr,
                       block: tl.constexpr):
    parts = tl.program_id(0) * block + tl.arange(0, block)
    rows = parts // heads
    features = tl.arange(0, 32)
    valid = rows < count
    position = tl.load(positions + rows * pos_stride, mask=valid, other=0).to(tl.int64)
    valid = valid & (position >= 0) & (position < capacity)
    trig = table + position[:, None] * 64 + features[None, :]
    cosine = tl.load(trig, mask=valid[:, None], other=1.0)
    sine = tl.load(trig + 32, mask=valid[:, None], other=0.0)
    base = rows * row_stride + (parts % heads) * head_stride + 192
    tail = states + base[:, None] + features[None, :]
    first = tl.load(tail, mask=valid[:, None], other=0.0).to(tl.float32)
    second = tl.load(tail + 32, mask=valid[:, None], other=0.0).to(tl.float32)
    tl.store(tail, first * cosine - second * sine, mask=valid[:, None])
    tl.store(tail + 32, first * sine + second * cosine, mask=valid[:, None])


def _draft_rotate(states, positions, frequencies, table):
    if table is None or states.shape[-1] != 256 or states.stride(-1) != 1 or positions.ndim != 1:
        return welm_dspark_apply_tail_rope(states, positions, frequencies)
    count, heads, width = states.shape
    if count != positions.numel():
        raise ValueError('Unexpected draft RoPE row count')
    if count:
        block = 8
        _draft_tail_kernel[(triton.cdiv(count * heads, block),)](
            states, positions, table, count, table.shape[0], states.stride(0), states.stride(1),
            positions.stride(0), heads, block, num_warps=1, enable_fp_fusion=False)
    return states


# --------------------------------------------------------------------------- #
# Pure-torch math, shared with the offline parity test.                       #
# --------------------------------------------------------------------------- #
def welm_dspark_inv_freq(
    *, rope_dim: int, theta: float, factor: float, orig_max: int,
    beta_fast: float, beta_slow: float,
) -> torch.Tensor:
    """YaRN frequencies exactly as the reference `Rotary.__init__` builds them
    (fp32), for the trailing `rope_dim` lanes."""
    i = torch.arange(0, rope_dim, 2).float()
    extrap = 1 / theta ** (i / rope_dim)

    def correction(n):
        return rope_dim * math.log(orig_max / (n * 2 * math.pi)) / (2 * math.log(theta))

    lo = max(math.floor(correction(beta_fast)), 0)
    hi = max(min(math.ceil(correction(beta_slow)), rope_dim - 1), lo + 1)
    ramp = ((torch.arange(rope_dim // 2).float() - lo) / (hi - lo)).clamp(0, 1)
    return extrap / factor * ramp + extrap * (1 - ramp)


def welm_dspark_apply_tail_rope(
    x: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor
) -> torch.Tensor:
    """Rotate the trailing len(inv_freq)*2 lanes of x[..., head_dim] (neox halves).

    x: [N, heads, head_dim]; positions: [N] absolute.  Angles in fp64: RoPE is
    relative, so absolute positions give the reference's local-coordinate
    result exactly, but only if pos*freq is not rounded at 1e5-scale positions.
    """
    rope_dim = inv_freq.numel() * 2
    angle = positions.to(torch.float64).unsqueeze(-1) * inv_freq.to(
        device=x.device, dtype=torch.float64
    )
    cos = angle.cos().to(torch.float32).unsqueeze(1)
    sin = angle.sin().to(torch.float32).unsqueeze(1)
    head = x[..., :-rope_dim]
    a, b = x[..., -rope_dim:].float().chunk(2, -1)
    rot = torch.cat((a * cos - b * sin, a * sin + b * cos), -1).to(x.dtype)
    return torch.cat((head, rot), -1)


# --------------------------------------------------------------------------- #
# Fused block attention.  The eager version below is ~60 tiny launches per
# layer (cat / float / permute / masked_fill / amax / exp / sum / div / two
# matmuls), 1.5 ms of the 3.5 ms draft step, all of it launch overhead: the
# real work is 24 query rows x 516 keys x 256 dims.  This kernel does the whole
# thing in one launch per layer, flash-style over the context window.
# --------------------------------------------------------------------------- #
_DSPARK_FUSED_ATTN = os.environ.get("WELM_DSPARK_FUSED_ATTN", "1") != "0"
_DSPARK_PRUNE_LAST = os.environ.get("WELM_DSPARK_PRUNE_LAST") == "1"
_DSPARK_PAGED = _DSPARK_FUSED_ATTN and os.environ.get("WELM_DSPARK_PAGED") == "1"
_DSPARK_SINGLE_SLOT = os.environ.get("WELM_DSPARK_SINGLE_SLOT") == "1"
_LOG2E = 1.4426950408889634


@triton.jit
def _welm_dspark_block_attn_fused(
    Q, KC, VC, KB, VB, VALID, SINK, OUT,
    sqb, sqk, sqh,
    skcb, skcs, skch,
    svcb, svcs, svch,
    skbb, skbk, skbh,
    svbb, svbk, svbh,
    svb,
    sob, sok, soh,
    SCALE,
    W: tl.constexpr, K: tl.constexpr, D: tl.constexpr,
    NH: tl.constexpr, NKV: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_S: tl.constexpr, BLOCK_K: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    """out[b, k, kvh*REP + r, :] = softmax([ctx ; block] + sink) @ [v_ctx ; v_blk].

    Rows are query slots: row m -> (r = m // K, k = m % K), head = kvh*REP + r.
    The sink logit only enters the denominator, so it seeds (m, l) = (sink, 1)
    exactly as welm_dspark_block_attention folds it in.
    """
    REP: tl.constexpr = NH // NKV
    pid = tl.program_id(0)
    b = pid // NKV
    kvh = pid % NKV
    rows = REP * K
    m = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    mmask = m < rows
    r = m // K
    kk = m % K
    head = kvh * REP + r
    d = tl.arange(0, D)

    q = tl.load(
        Q + b * sqb + kk[:, None] * sqk + head[:, None] * sqh + d[None, :],
        mask=mmask[:, None], other=0.0,
    )  # [BLOCK_M, D] bf16
    sink = tl.load(SINK + head, mask=mmask, other=0.0).to(tl.float32)
    m_i = sink
    l_i = tl.full((BLOCK_M,), 1.0, tl.float32)
    acc = tl.zeros((BLOCK_M, D), tl.float32)
    s2 = SCALE * 1.4426950408889634

    for s0 in range(0, W, BLOCK_S):
        keys = s0 + tl.arange(0, BLOCK_S)
        kmask = keys < W
        if PAGE_SIZE:
            locations = tl.load(VALID + b * svb + keys, mask=kmask, other=-1)
            ok = locations >= 0
            locations = tl.maximum(locations, 0)
            pages = (locations // PAGE_SIZE).to(tl.int64)
            offsets = locations % PAGE_SIZE
            key_base = pages * skcb + kvh * skcs + offsets * skch
            value_base = pages * svcb + kvh * svcs + offsets
            key_ptr = KC + key_base[:, None] + d[None, :]
            value_ptr = VC + value_base[:, None] + d[None, :] * svch
        else:
            ok = tl.load(VALID + b * svb + keys, mask=kmask, other=0)
            key_ptr = KC + b * skcb + keys[:, None] * skcs + kvh * skch + d[None, :]
            value_ptr = VC + b * svcb + keys[:, None] * svcs + kvh * svch + d[None, :]
        kt = tl.load(key_ptr, mask=kmask[:, None], other=0.0)
        s = tl.dot(q, tl.trans(kt)) * s2
        s = tl.where((ok != 0)[None, :] & kmask[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        if PAGE_SIZE:
            vv = tl.load(value_ptr, mask=ok[:, None], other=0.0)
        else:
            vv = tl.load(value_ptr, mask=kmask[:, None], other=0.0)
        # p in bf16 would cost ~0.2% of the output; a hi/lo pair keeps the PV
        # product at fp32 accuracy for the price of one more tiny mmac.
        p_hi = p.to(tl.bfloat16)
        p_lo = (p - p_hi.to(tl.float32)).to(tl.bfloat16)
        acc = acc * alpha[:, None] + tl.dot(p_hi, vv) + tl.dot(p_lo, vv)
        m_i = m_new

    kb = tl.arange(0, BLOCK_K)
    kbmask = kb < K
    kbt = tl.load(
        KB + b * skbb + kb[:, None] * skbk + kvh * skbh + d[None, :],
        mask=kbmask[:, None], other=0.0,
    )
    s = tl.dot(q, tl.trans(kbt)) * s2
    s = tl.where(kbmask[None, :], s, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(s, 1))
    alpha = tl.exp2(m_i - m_new)
    p = tl.exp2(s - m_new[:, None])
    l_i = l_i * alpha + tl.sum(p, 1)
    vvt = tl.load(
        VB + b * svbb + kb[:, None] * svbk + kvh * svbh + d[None, :],
        mask=kbmask[:, None], other=0.0,
    )
    p_hi = p.to(tl.bfloat16)
    p_lo = (p - p_hi.to(tl.float32)).to(tl.bfloat16)
    acc = acc * alpha[:, None] + tl.dot(p_hi, vvt) + tl.dot(p_lo, vvt)

    out = acc / l_i[:, None]
    tl.store(
        OUT + b * sob + kk[:, None] * sok + head[:, None] * soh + d[None, :],
        out.to(OUT.dtype.element_ty), mask=mmask[:, None],
    )


def _welm_dspark_block_attention_fused(q, k_blk, v_blk, k_ctx, v_ctx, ctx_valid, sink, scale):
    bs, K, nh, d = q.shape
    nkv = k_blk.shape[2]
    paged = ctx_valid.dtype != torch.bool
    W = ctx_valid.shape[1]
    rows = (nh // nkv) * K
    block_m = 16 if _DSPARK_SINGLE_SLOT and K == 1 else (32 if rows <= 32 else 16)
    wk = max(16, triton.next_power_of_2(K))
    block_s = int(os.environ.get("WELM_DSPARK_ATTN_BLOCK_S", "32"))
    stages = int(os.environ.get("WELM_DSPARK_ATTN_STAGES", "1"))
    out = torch.empty((bs, K, nh, d), dtype=q.dtype, device=q.device)
    grid = (bs * nkv, triton.cdiv(rows, block_m))
    _welm_dspark_block_attn_fused[grid](
        q, k_ctx, v_ctx, k_blk, v_blk, ctx_valid if paged else ctx_valid.view(torch.uint8), sink, out,
        q.stride(0), q.stride(1), q.stride(2),
        k_ctx.stride(0), k_ctx.stride(1), k_ctx.stride(2),
        v_ctx.stride(0), v_ctx.stride(1), v_ctx.stride(2),
        k_blk.stride(0), k_blk.stride(1), k_blk.stride(2),
        v_blk.stride(0), v_blk.stride(1), v_blk.stride(2),
        ctx_valid.stride(0),
        out.stride(0), out.stride(1), out.stride(2),
        scale,
        W=W, K=K, D=d, NH=nh, NKV=nkv,
        BLOCK_M=block_m, BLOCK_S=block_s, BLOCK_K=wk,
        PAGE_SIZE=k_ctx.shape[2] if paged else 0,
        num_warps=4, num_stages=stages,
    )
    return out.view(bs, K, nh * d)


def welm_dspark_block_attention(
    q: torch.Tensor,  # [bs, K, nh, d]
    k_blk: torch.Tensor,  # [bs, K, nkv, d]
    v_blk: torch.Tensor,  # [bs, K, nkv, d]
    k_ctx: torch.Tensor,  # [bs, W, nkv, d]
    v_ctx: torch.Tensor,  # [bs, W, nkv, d]
    ctx_valid: torch.Tensor,  # [bs, W] bool
    sink: torch.Tensor,  # [nh]
    scale: float,
) -> torch.Tensor:
    """Every block slot attends to the same W context keys plus all K block keys,
    with a per-head sink logit in the denominator.  Returns [bs, K, nh*d]."""
    bs, K, nh, d = q.shape
    nkv = k_blk.shape[2]
    if _DSPARK_FUSED_ATTN and q.dtype == torch.bfloat16 and d >= 16:
        return _welm_dspark_block_attention_fused(
            q, k_blk, v_blk, k_ctx, v_ctx, ctx_valid, sink, scale
        )
    rep = nh // nkv
    k = torch.cat((k_ctx, k_blk), 1).float()  # [bs, S, nkv, d]
    v = torch.cat((v_ctx, v_blk), 1).float()
    S = k.shape[1]
    # head h uses kv head h // rep (reference repeat_interleave on dim 2)
    qg = q.float().view(bs, K, nkv, rep, d).permute(0, 2, 3, 1, 4).reshape(bs, nkv, rep * K, d)
    kt = k.permute(0, 2, 3, 1)  # [bs, nkv, d, S]
    scores = torch.matmul(qg, kt) * scale  # [bs, nkv, rep*K, S]
    valid = torch.cat(
        (ctx_valid, torch.ones(bs, K, dtype=torch.bool, device=q.device)), 1
    )
    scores = scores.masked_fill(~valid[:, None, None, :], float("-inf"))
    s = sink.float().view(nkv, rep, 1).expand(nkv, rep, K).reshape(1, nkv, rep * K, 1)
    m = torch.maximum(scores.amax(-1, keepdim=True), s)
    p = torch.exp(scores - m)
    denom = p.sum(-1, keepdim=True) + torch.exp(s - m)
    out = torch.matmul(p / denom, v.permute(0, 2, 1, 3))  # [bs, nkv, rep*K, d]
    out = out.view(bs, nkv, rep, K, d).permute(0, 3, 1, 2, 4).reshape(bs, K, nh * d)
    return out.to(q.dtype)


# --------------------------------------------------------------------------- #
# Modules                                                                     #
# --------------------------------------------------------------------------- #
class WelmDSparkAttention(nn.Module):
    def __init__(self, config, layer_id: int, quant_config=None, prefix: str = ""):
        super().__init__()
        hidden = int(config.hidden_size)
        par = get_parallel()
        tp_size, tp_rank = int(par.tp_size), int(par.tp_rank)
        self.total_num_heads = int(config.num_attention_heads)
        self.total_num_kv_heads = int(config.num_key_value_heads)
        self.head_dim = int(config.head_dim)
        if self.total_num_heads % tp_size or self.total_num_kv_heads % tp_size:
            raise ValueError(
                "WeLM dspark draft needs heads divisible by tp: "
                f"heads={self.total_num_heads} kv={self.total_num_kv_heads} tp={tp_size}"
            )
        self.num_heads = self.total_num_heads // tp_size
        self.num_kv_heads = self.total_num_kv_heads // tp_size
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.tp_rank = tp_rank
        eps = float(config.rms_norm_eps)

        self.qkv_proj = QKVParallelLinear(
            hidden_size=hidden,
            head_size=self.head_dim,
            total_num_heads=self.total_num_heads,
            total_num_kv_heads=self.total_num_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("qkv_proj", prefix),
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("o_proj", prefix),
        )
        self.k_norm = RMSNorm(self.head_dim, eps=eps)
        self.o_norm = RMSNorm(hidden, eps=eps)
        # Full (unsharded) sink; forward narrows to this rank's heads.
        self.attn_sink = nn.Parameter(
            torch.zeros(self.total_num_heads), requires_grad=False
        )

        # transformers>=5 folds rope_theta into rope_parameters/rope_scaling.
        rs = dict(getattr(config, "rope_scaling", None) or getattr(config, "rope_parameters", None) or {})
        theta = getattr(config, "rope_theta", None) or rs["rope_theta"]
        self.register_buffer(
            "inv_freq",
            welm_dspark_inv_freq(
                rope_dim=int(config.qk_rope_head_dim),
                theta=float(theta),
                factor=float(rs["factor"]),
                orig_max=int(rs["original_max_position_embeddings"]),
                beta_fast=float(rs["beta_fast"]),
                beta_slow=float(rs["beta_slow"]),
            ),
            persistent=False,
        )
        self.scale = self.head_dim ** -0.5 * (0.1 * math.log(float(rs["factor"])) + 1.0) ** 2
        self.rope_table = None

        # Only used as the layer handle for pool.set_kv_buffer(); never called.
        self.attn = RadixAttention(
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            scaling=self.scale,
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_id,
        )

    def local_sink(self) -> torch.Tensor:
        s = self.tp_rank * self.num_heads
        return self.attn_sink[s : s + self.num_heads]

    def kv_from_hidden(
        self, h: torch.Tensor, positions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        w = self.qkv_proj.weight[self.q_size : self.q_size + 2 * self.kv_size]
        kv = F.linear(h, w)
        k, v = kv.split([self.kv_size, self.kv_size], -1)
        k = self.k_norm(k.reshape(-1, self.head_dim)).view(-1, self.num_kv_heads, self.head_dim)
        k = _draft_rotate(k, positions, self.inv_freq, self.rope_table)
        return k, v.reshape(-1, self.num_kv_heads, self.head_dim)

    def forward(
        self,
        h: torch.Tensor,  # [bs*K, hidden]
        positions: torch.Tensor,  # [bs*K]
        k_ctx: torch.Tensor,
        v_ctx: torch.Tensor,
        ctx_valid: torch.Tensor,
        bs: int,
        K: int,
        keep_slots: Optional[int] = None,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(h)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], -1)
        q = _draft_rotate(
            q.reshape(-1, self.num_heads, self.head_dim), positions, self.inv_freq, self.rope_table
        )
        k = self.k_norm(k.reshape(-1, self.head_dim)).view(-1, self.num_kv_heads, self.head_dim)
        k = _draft_rotate(k, positions, self.inv_freq, self.rope_table)
        v = v.reshape(-1, self.num_kv_heads, self.head_dim)
        out = welm_dspark_block_attention(
            q.view(bs, K, self.num_heads, self.head_dim),
            k.view(bs, K, self.num_kv_heads, self.head_dim),
            v.view(bs, K, self.num_kv_heads, self.head_dim),
            k_ctx,
            v_ctx,
            ctx_valid,
            self.local_sink(),
            self.scale,
        )
        if keep_slots is not None:
            out = out[:, :keep_slots].contiguous()
        out, _ = self.o_proj(out.view(-1, self.q_size))
        return self.o_norm(out)


class WelmDSparkMLP(nn.Module):
    def __init__(self, config, quant_config=None, prefix: str = ""):
        super().__init__()
        hidden, inter = int(config.hidden_size), int(config.intermediate_size)
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden, [inter] * 2, bias=False, quant_config=quant_config,
            prefix=add_prefix("gate_up_proj", prefix),
        )
        self.down_proj = RowParallelLinear(
            inter, hidden, bias=False, quant_config=quant_config,
            prefix=add_prefix("down_proj", prefix),
        )
        self.act_fn = SiluAndMul()

    def forward(self, x):
        gu, _ = self.gate_up_proj(x)
        x, _ = self.down_proj(self.act_fn(gu))
        return x


class WelmDSparkLayer(nn.Module):
    def __init__(self, config, layer_id: int, quant_config=None, prefix: str = ""):
        super().__init__()
        eps = float(config.rms_norm_eps)
        self.input_layernorm = RMSNorm(int(config.hidden_size), eps=eps)
        self.self_attn = WelmDSparkAttention(
            config, layer_id, quant_config, add_prefix("self_attn", prefix)
        )
        self.post_attention_layernorm = RMSNorm(int(config.hidden_size), eps=eps)
        self.mlp = WelmDSparkMLP(config, quant_config, add_prefix("mlp", prefix))


class WelmDSparkBackbone(DFlashDraftModel):
    """Replaces DFlashDraftModel.__init__/forward; keeps its type so every
    isinstance / attribute probe in the DFLASH-family runtime still matches."""

    supports_fused_context_kv = False
    uses_own_vocab_modules = False
    # Ask TargetHiddenKvInjector for per-row request slots (h_anchor bookkeeping).
    welm_wants_state_slot = True

    def __init__(self, config, quant_config=None, prefix: str = "") -> None:
        nn.Module.__init__(self)
        self.config = config
        hidden = int(config.hidden_size)
        eps = float(config.rms_norm_eps)
        n_layers = int(config.num_hidden_layers)
        self.block_size = int(config.dspark_block_size)
        self.swa = int(config.dspark_swa)
        self.candidate_selector = None
        self.num_context_features = WELM_DSPARK_NUM_CTX_FEATURES

        self.layers = nn.ModuleList(
            [
                WelmDSparkLayer(config, i, quant_config, add_prefix(f"layers.{i}", prefix))
                for i in range(n_layers)
            ]
        )
        self.norm = RMSNorm(hidden, eps=eps)  # reference head_norm
        # build_ctx: main_norm(main_proj(cat(l0, aux))); l0 = layer-0 input norm of e
        self.l0_norm = RMSNorm(hidden, eps=eps)
        self.fc = nn.Linear(WELM_DSPARK_NUM_CTX_FEATURES * hidden, hidden, bias=False)
        self.hidden_norm = RMSNorm(hidden, eps=eps)  # reference main_norm
        # build_input: eh_proj(cat(e_norm(e_bonus), h_norm(h_anchor)))
        self.e_norm = RMSNorm(hidden, eps=eps)
        self.h_norm = RMSNorm(hidden, eps=eps)
        self.eh_proj = nn.Linear(2 * hidden, hidden, bias=True)

        # Runtime handles, set by welm_attach_runtime() before graph capture.
        self._target_model = None
        self._draft_pool = None
        self._req_to_token = None
        self._ngram_ring = None
        self.anchor_buf: Optional[torch.Tensor] = None
        self._anchor_dummy_row = 0
        self._warned = set()

    # ---- runtime wiring -------------------------------------------------- #
    def welm_attach_runtime(self, *, target_model, draft_pool, req_to_token) -> None:
        from sglang.srt.models.welmv4 import WelmSpecNgramRing

        self._target_model = target_model
        # The draft KV pool is allocated after the worker is built, so accept
        # a zero-arg resolver and bind/validate on first use (_pool()).
        self._draft_pool = None
        self._draft_pool_resolver = draft_pool if callable(draft_pool) else (lambda: draft_pool)
        self._req_to_token = req_to_token
        dev = self.fc.weight.device
        if _DSPARK_ROPE_TABLE:
            frequencies = self.layers[0].self_attn.inv_freq.to(dev)
            if frequencies.numel() != 32:
                raise ValueError('Draft RoPE cache requires 64 rotary dimensions')
            table = _draft_rope_table(frequencies, req_to_token.shape[1] + self.block_size + 64)
            for layer in self.layers:
                if not torch.equal(frequencies, layer.self_attn.inv_freq.to(dev)):
                    raise ValueError('Inconsistent draft rotary frequencies')
                layer.self_attn.rope_table = table
            logger.info('WeLM dspark cached tail RoPE: %d positions', table.shape[0])
        rows = int(req_to_token.shape[0])
        self._anchor_dummy_row = rows
        self.anchor_buf = torch.zeros(
            rows + 1, int(self.config.hidden_size), dtype=self.fc.weight.dtype, device=dev
        )
        self._ngram_ring = WelmSpecNgramRing.ensure(dev)
        logger.info(
            "WeLM dspark draft attached: req rows=%d, swa=%d, block=%d",
            rows, self.swa, self.block_size,
        )

    def _pool(self):
        if self._draft_pool is None:
            pool = self._draft_pool_resolver()
            k0 = pool.k_buffer[0]
            if k0.dtype != torch.bfloat16:
                raise ValueError(
                    "WeLM dspark draft reads its KV pool directly and needs it in bf16; got "
                    f"{k0.dtype}. Pass --speculative-draft-kv-cache-dtype bfloat16."
                )
            if k0.dim() != 4:
                raise ValueError(f"unexpected draft KV layout {tuple(k0.shape)}")
            logger.info("WeLM dspark draft KV pool bound: k_buffer[0]=%s page_size=%d",
                        tuple(k0.shape), int(pool.page_size))
            self._draft_pool = pool
        return self._draft_pool

    def _warn_once(self, key, msg):
        if key not in self._warned:
            self._warned.add(key)
            logger.warning(msg)

    def set_block_size(self, block_size: int) -> None:
        if int(block_size) != self.block_size:
            # Trained block structure (anchor slot + block_size-1 masks) is
            # fixed; a shorter proposal is fine (the worker slices), a longer
            # one is not what the model was trained for.
            self._warn_once("bs", f"WeLM dspark: runtime block {block_size} != trained {self.block_size}")
        self.block_size = int(block_size)

    def get_attention_sliding_window_size(self):
        return None

    # ---- context features ------------------------------------------------ #
    def project_target_hidden(self, target_hidden: torch.Tensor) -> torch.Tensor:
        H = int(self.config.hidden_size)
        if target_hidden.shape[-1] != WELM_DSPARK_NUM_TARGET_FEATURES * H:
            raise ValueError(
                f"WeLM dspark expects {WELM_DSPARK_NUM_TARGET_FEATURES}x{H} target "
                f"features per token, got {tuple(target_hidden.shape)}"
            )
        # WeLM keeps the residual stream in fp32; the draft (and the customer's
        # capture) is bf16.
        th = target_hidden[:, : WELM_DSPARK_NUM_CTX_FEATURES * H].to(self.fc.weight.dtype)
        e = th[:, :H]
        aux = th[:, H:]
        x = torch.cat((self.l0_norm(e.contiguous()), aux), -1)
        return self.hidden_norm(self.fc(x))

    def project_target_hidden_partial(self, *a, **k):
        raise NotImplementedError("WeLM dspark draft does not support PP partial projection")

    def write_target_hidden_kv(
        self,
        *,
        target_hidden: torch.Tensor,
        pool,
        positions: torch.Tensor,
        cache_loc: torch.Tensor,
        cache_loc_2d: Optional[torch.Tensor] = None,
        commit_lens: Optional[torch.Tensor] = None,
        state_slot: Optional[torch.Tensor] = None,
        final_pos: Optional[torch.Tensor] = None,
    ) -> None:
        H = int(self.config.hidden_size)
        ctx = self.project_target_hidden(target_hidden)
        positions = positions.to(torch.int64)
        for layer in self.layers:
            attn = layer.self_attn
            k, v = attn.kv_from_hidden(ctx, positions)
            if cache_loc_2d is not None and commit_lens is not None:
                pool.set_kv_buffer_prefix_valid(attn.attn, cache_loc_2d, commit_lens, k, v, None, None)
            else:
                pool.set_kv_buffer(attn.attn, cache_loc, k, v, None, None)
        _dump(
            "inject", target_hidden=target_hidden, positions=positions,
            state_slot=state_slot, final_pos=final_pos, commit_lens=commit_lens,
            cache_loc_2d=cache_loc_2d,
        )
        self._record_anchor(
            hpre=target_hidden[:, WELM_DSPARK_NUM_CTX_FEATURES * H :],
            positions=positions,
            cache_loc_2d=cache_loc_2d,
            commit_lens=commit_lens,
            state_slot=state_slot,
            final_pos=final_pos,
        )

    def _record_anchor(self, *, hpre, positions, cache_loc_2d, commit_lens, state_slot, final_pos):
        if self.anchor_buf is None:
            raise RuntimeError("WeLM dspark: welm_attach_runtime() was not called")
        if state_slot is None:
            self._warn_once(
                "noslot", "WeLM dspark: injection without state_slot; h_anchor not updated"
            )
            return
        if (_DSPARK_ANCHOR and cache_loc_2d is None and commit_lens is None and final_pos is not None
                and hpre.ndim == 2 and hpre.shape[0] >= 512 and hpre.shape[1] == 2048
                and hpre.stride(1) == 1 and self.anchor_buf.dtype == torch.bfloat16
                and self.anchor_buf.is_contiguous() and not torch.cuda.is_current_stream_capturing()
                and all(item.numel() == hpre.shape[0] and item.is_contiguous()
                        for item in (positions, final_pos, state_slot))):
            _draft_anchor_write(hpre, positions, final_pos, state_slot, self.anchor_buf)
            self._warn_once('anchor_write', 'WeLM dspark sparse prefill anchor active')
            return
        hpre = hpre.to(self.anchor_buf.dtype)
        slot = state_slot.to(torch.int64)
        if cache_loc_2d is not None and commit_lens is not None:
            # verify: rows [bs, W]; the anchor is the last committed row.
            bsz, W = cache_loc_2d.shape
            j = (commit_lens.to(torch.int64) - 1).clamp(0, W - 1)
            ar = torch.arange(bsz, device=hpre.device)
            self.anchor_buf[slot.view(bsz, W)[:, 0]] = hpre.reshape(bsz, W, -1)[ar, j]
        elif final_pos is not None:
            # prefill (incl. chunks): the anchor is each request's last row.
            sel = positions == final_pos.to(torch.int64)
            idx = torch.where(sel, slot, torch.full_like(slot, self._anchor_dummy_row))
            self.anchor_buf[idx] = hpre
        else:
            self._warn_once("nopos", "WeLM dspark: injection without commit_lens/final_pos")

    def write_projected_context_kv(self, **kw):
        raise NotImplementedError("WeLM dspark draft does not support PP projected context")

    # ---- block forward --------------------------------------------------- #
    def _bonus_input(self, bonus_ids, rows, pos0, base):
        """OE-blended model input of the bonus token, as the target would build
        it: predecessors come from the on-device n-gram ring that the target's
        prefill/verify forwards keep up to date."""
        from sglang.srt.managers.schedule_batch import NGramInputIds
        from sglang.srt.models.welmv4 import _welm_read_ring

        tm = self._target_model.model
        if len(getattr(tm, "oe_grams", [])) == 0:
            return base
        grams = _welm_read_ring(self._ngram_ring, rows.to(torch.int64), pos0.to(torch.int64))
        fb = SimpleNamespace(n_gram_input_ids=NGramInputIds(input_ids_grams=grams))
        return tm._compute_oe_embedding(bonus_ids, fb, base)

    def _context_locations(self, rows, anchor):
        W = self.swa
        cp = anchor.unsqueeze(1) - (W - 1) + torch.arange(W, device=anchor.device)
        valid = cp >= 0
        cp = cp.clamp(0, self._req_to_token.shape[1] - 1)
        locs = self._req_to_token[rows.to(torch.int64).unsqueeze(1), cp]
        return locs, valid

    def _gather_ctx(self, layer_id, rows, anchor):
        pool = self._pool()
        locs, valid = self._context_locations(rows, anchor)
        locs = locs.to(torch.int64)
        ps = int(pool.page_size)
        pg, off = locs // ps, locs % ps
        kb = pool.k_buffer[layer_id - pool.start_layer]  # [pages, H, ps, D]
        vb = pool.v_buffer[layer_id - pool.start_layer]  # [pages, H, D, ps]
        return kb[pg, :, off, :], vb[pg, :, :, off], valid

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        get_embedding: bool = False,
        pp_proxy_tensors=None,
    ) -> LogitsProcessorOutput:
        K = self.block_size  # trained block; runtime block Kr may be shorter
        T = positions.shape[0]
        if T == 0:
            return LogitsProcessorOutput(next_token_logits=None, hidden_states=positions.new_empty((0, int(self.config.hidden_size)), dtype=self.fc.weight.dtype))
        bs = int(forward_batch.req_pool_indices.shape[0])
        if bs == 0 or T % bs:
            raise RuntimeError(f"WeLM dspark: {T} block tokens for {bs} requests")
        Kr = T // bs
        if Kr > K:
            raise RuntimeError(f"WeLM dspark: runtime block {Kr} > trained {K}")
        if _DSPARK_SINGLE_SLOT:
            if Kr != 1:
                raise RuntimeError('Single-slot draft requires gamma=1')
            K = Kr
            self._warn_once('single_slot', 'WeLM dspark single-slot proposal')
        if input_embeds is None:
            input_embeds = self.forward_embed(input_ids)
        H = input_embeds.shape[-1]
        emb = input_embeds.view(bs, Kr, H)
        rows = forward_batch.req_pool_indices[:bs]
        pos2 = positions.view(bs, Kr)
        pos0 = pos2[:, 0]
        bonus = input_ids.view(bs, Kr)[:, 0]
        if Kr < K:
            # Block attention is non-causal: slot 0 saw the mask slots in
            # training, so compute the full trained block and keep Kr slots.
            mid = torch.full((1,), int(self.config.mask_token_id), dtype=input_ids.dtype, device=input_ids.device)
            mrow = self.forward_embed(mid).view(1, 1, H).expand(bs, K - Kr, H)
            emb = torch.cat((emb, mrow.to(emb.dtype)), 1)
            pos2 = pos0.unsqueeze(1) + torch.arange(K, device=pos0.device, dtype=pos0.dtype)
        positions_full = pos2.reshape(-1)

        e_bonus = self._bonus_input(bonus, rows, pos0, emb[:, 0]).to(self.fc.weight.dtype)
        h_anchor = self.anchor_buf[rows.to(torch.int64)]
        z = self.eh_proj(torch.cat((self.e_norm(e_bonus.contiguous()), self.h_norm(h_anchor)), -1))
        if K == 1:
            u = z.to(emb.dtype)
        else:
            u = torch.cat((z.unsqueeze(1).to(emb.dtype), emb[:, 1:]), 1).reshape(bs * K, H)

        anchor = pos0.to(torch.int64) - 1
        if _DSPARK_PAGED:
            pool = self._pool()
            locations, active = self._context_locations(rows, anchor)
            valid = locations.masked_fill(~active, -1).contiguous()
            self._warn_once('paged', 'WeLM dspark direct paged SWA')
        prune_last = _DSPARK_PRUNE_LAST and Kr < K and len(self.layers) > 0
        for i, layer in enumerate(self.layers):
            attn = layer.self_attn
            if _DSPARK_PAGED:
                index = attn.attn.layer_id - pool.start_layer
                k_ctx, v_ctx = pool.k_buffer[index], pool.v_buffer[index]
            else:
                k_ctx, v_ctx, valid = self._gather_ctx(attn.attn.layer_id, rows, anchor)
            keep_slots = Kr if prune_last and i == len(self.layers) - 1 else None
            update = attn(layer.input_layernorm(u), positions_full, k_ctx, v_ctx, valid, bs, K, keep_slots)
            if keep_slots is not None:
                u = u.view(bs, K, H)[:, :Kr].reshape(bs * Kr, H)
                self._warn_once('prune_last', f'WeLM dspark last projection slots: {Kr}/{K}')
            u = u + update
            u = u + layer.mlp(layer.post_attention_layernorm(u))
        out = self.norm(u)
        if Kr < K and not prune_last:
            out = out.view(bs, K, H)[:, :Kr].reshape(bs * Kr, H)
        _dump(
            "block", input_ids=input_ids, positions=positions, rows=rows,
            e_bonus=e_bonus, h_anchor=h_anchor, hidden=out,
        )
        return LogitsProcessorOutput(next_token_logits=None, hidden_states=out)

    # ---- weights --------------------------------------------------------- #
    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        stacked = [
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]
        params = dict(self.named_parameters())
        loaded = set()
        for name, w in weights:
            for pname, wname, shard in stacked:
                if f".{wname}." in name:
                    target = name.replace(wname, pname)
                    p = params[target]
                    p.weight_loader(p, w, shard)
                    loaded.add(target)
                    break
            else:
                if name not in params:
                    raise ValueError(f"WeLM dspark: unexpected weight {name!r}")
                p = params[name]
                getattr(p, "weight_loader", default_weight_loader)(p, w)
                loaded.add(name)
        missing = {
            n for n in params
            if not n.startswith(("markov_head.", "confidence_head.")) and n not in loaded
        }
        if missing:
            raise ValueError(f"WeLM dspark: checkpoint is missing {sorted(missing)}")


class WelmDSparkDraftModel(DSparkDraftMixin, WelmDSparkBackbone):
    # DSparkDraftMixin precedes the backbone in the MRO and carries generic
    # DFlash KV writers; the WeLM layout (6 features, anchor/state slots,
    # sink/o_norm attention) must win.
    write_target_hidden_kv = WelmDSparkBackbone.write_target_hidden_kv
    write_projected_context_kv = WelmDSparkBackbone.write_projected_context_kv

    def prune_to_ctx_kv_injection(self) -> None:
        self.markov_head = None
        self.confidence_head = None

    def _warmup_fused_block_attn(self) -> None:
        """Compile the fused block-attention kernel before graph capture."""
        if not _DSPARK_FUSED_ATTN or not self.layers:
            return
        try:
            attn = self.layers[0].self_attn
            nh, nkv, d = attn.num_heads, attn.num_kv_heads, attn.head_dim
            K, W = int(self.block_size), int(self.swa)
            if _DSPARK_SINGLE_SLOT:
                K = 1
            dev = self.fc.weight.device
            q = torch.zeros(1, K, nh, d, dtype=torch.bfloat16, device=dev)
            kb = torch.zeros(1, K, nkv, d, dtype=torch.bfloat16, device=dev)
            kc = torch.zeros(1, W, nkv, d, dtype=torch.bfloat16, device=dev)
            valid = torch.ones(1, W, dtype=torch.bool, device=dev)
            sink = torch.zeros(nh, dtype=torch.bfloat16, device=dev)
            _welm_dspark_block_attention_fused(q, kb, kb, kc, kc, valid, sink, 0.05)
            if _DSPARK_PAGED:
                pool = self._pool()
                keys, values = pool.k_buffer[0], pool.v_buffer[0]
                if (keys.stride(-1) != 1 or values.stride(-1) != 1 or
                        keys.shape != (keys.shape[0], nkv, pool.page_size, d) or
                        values.shape != (keys.shape[0], nkv, d, pool.page_size)):
                    raise ValueError('Unsupported WeLM draft KV layout')
                locations = torch.full((1, W), -1, dtype=self._req_to_token.dtype, device=dev)
                _welm_dspark_block_attention_fused(q, kb, kb, keys, values, locations, sink, 0.05)
        except Exception as exc:  # never block startup on a warmup
            if _DSPARK_PAGED:
                raise
            logger.warning("WeLM dspark: fused block-attn warmup failed: %s", exc)

    def warmup_dspark_projections(self) -> None:
        """Compile the weight-streaming tiles of the two draft projections.

        Both run inside the decode CUDA graph, and Triton JIT is not safe
        during capture, so every band has to be built here (called from
        DSparkWorkerV2.init_attention_backends, after attach, before capture).
        """
        try:
            from sglang.srt.layers.welmv4_fast_op import warmup_skinny_gemm
            from sglang.srt.models.dspark import _MARKOV_W2_CFGS, _welm_skinny_proj_on
        except Exception:
            return
        if not _welm_skinny_proj_on():
            return
        self._warmup_fused_block_attn()
        w2 = getattr(getattr(self, "markov_head", None), "markov_w2", None)
        w = getattr(w2, "weight", None)
        if w is not None and _MARKOV_W2_CFGS:
            warmup_skinny_gemm(w, _MARKOV_W2_CFGS)
        lm_w = getattr(getattr(self, "lm_head", None), "weight", None)
        if lm_w is not None and lm_w.dtype == torch.bfloat16:
            warmup_skinny_gemm(lm_w)


EntryClass = [WelmDSparkDraftModel]
