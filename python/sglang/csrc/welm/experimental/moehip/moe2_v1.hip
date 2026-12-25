// WeLM bf16 grouped MoE GEMMs on gfx938, LDS-tiled mmac 16x16x16 bf16, drop-in for sglang's
// invoke_fused_moe_kernel on the moe_align_block_size layout (sorted_token_ids / expert_ids,
// blocks of BM rows that all belong to one expert; ids >= numel are padding).
//
// UP   : C1[id, j] = silu(x[id/topk] . W1[e, 2j]) * (x[id/topk] . W1[e, 2j+1])  j < N (W1 = [E, 2N, K],
//        gate/up rows interleaved by unquant.py for the fused-SwiGLU path)
// DOWN : C2[id, h] = w[id] * (C1[id] . W2[e, h])                                (W2 = [E, H, N])
// Block = 128 A rows x 128 B rows, 4 waves (2 x 2), wave tile 64 x 64, BK = 32 double-buffered in LDS.
// Both operands are K-contiguous; within a 32-wide K chunk lane (c, g) feeds mmac step s with
// k = 8g + 4s + i (same permutation for A and B, so the dot product is unchanged).
// mmac lane layout (lane l, c = l % 16, g = l / 16): A[m=c][k=4g+i], B[k=4g+i][n=c], C[m=c][n=g+4i].
// The epilogue goes through LDS so global stores are full 16-byte row segments.
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef float f4 __attribute__((ext_vector_type(4)));
typedef unsigned short u4 __attribute__((__vector_size__(4 * sizeof(unsigned short))));
typedef unsigned short u8 __attribute__((__vector_size__(8 * sizeof(unsigned short))));

__device__ __forceinline__ uint16_t f2bf(float x) {
  uint32_t u = __float_as_uint(x);
  u += 0x7fff + ((u >> 16) & 1);
  return (uint16_t)(u >> 16);
}
__device__ __forceinline__ float bf2f(uint16_t v) { return __uint_as_float((uint32_t)v << 16); }
__device__ __forceinline__ u4 lo4(const u8& v) { return u4{v[0], v[1], v[2], v[3]}; }
__device__ __forceinline__ u4 hi4(const u8& v) { return u4{v[4], v[5], v[6], v[7]}; }

constexpr int BM = 128, BN = 128, BK = 32, LDK = BK + 8;  // +16 B row pad: conflict-free b128 reads
constexpr int MT = 4, NF = 4;                               // wave tile 64 x 64
constexpr int TILE = BM * LDK;                              // elements per operand per stage
constexpr int LDC_UP = BN / 2 + 8, LDC_DN = BN + 8;
constexpr int SMEM = 4 * TILE > BM * LDC_DN ? 4 * TILE : BM * LDC_DN;

template <bool UP>
__global__ __launch_bounds__(256) void moe_gemm2(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ W, uint16_t* __restrict__ C,
    const int32_t* __restrict__ sorted_ids, const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ ntpp, const float* __restrict__ topk_w, int numel, int topk, int K,
    int NB,      // B rows per expert: UP 2N, DOWN H
    int ncol) {  // output columns: UP N, DOWN H
  __shared__ __attribute__((aligned(16))) uint16_t sm[SMEM];
  const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63, c = lane & 15, g = lane >> 4;
  const int wm = wave >> 1, wn = wave & 1;
  const int mblk = blockIdx.y;
  if (mblk * BM >= *ntpp) return;
  const int e = expert_ids[mblk];
  if (e < 0) return;
  const int brow0 = blockIdx.x * BN;  // first B row of this block

  // Global -> LDS assignment: 4 threads per 64-byte row segment, rows tid/4 and tid/4 + 64.
  const int lr = tid >> 2, lp = (tid & 3) * 8;
  const uint16_t* ga[2];
  const uint16_t* gb[2];
  int sa[2], sb[2];
#pragma unroll
  for (int p = 0; p < 2; p++) {
    const int r = lr + 64 * p;
    const int id = sorted_ids[mblk * BM + r];
    const int row = id < numel ? (UP ? id / topk : id) : 0;
    ga[p] = A + (size_t)row * K + lp;
    gb[p] = W + ((size_t)e * NB + brow0 + r) * K + lp;
    sa[p] = r * LDK + lp;
    // UP: de-interleave so LDS rows 0..63 are gate, 64..127 the matching up rows
    sb[p] = (UP ? ((r & 1) * 64 + (r >> 1)) : r) * LDK + lp;
  }
  // LDS -> register fragment offsets (within one operand stage).
  int fa[MT], fb[NF];
#pragma unroll
  for (int t = 0; t < MT; t++) fa[t] = (wm * 64 + 16 * t + c) * LDK + 8 * g;
#pragma unroll
  for (int f = 0; f < NF; f++) {
    // UP: wave wn owns output cols 32wn..32wn+31: tiles 0,1 gate rows, tiles 2,3 up rows
    const int r = UP ? ((f >> 1) * 64 + wn * 32 + 16 * (f & 1) + c) : (wn * 64 + 16 * f + c);
    fb[f] = r * LDK + 8 * g;
  }

  f4 acc[MT][NF];
#pragma unroll
  for (int t = 0; t < MT; t++)
#pragma unroll
    for (int f = 0; f < NF; f++) acc[t][f] = f4{0.f, 0.f, 0.f, 0.f};

  uint16_t* sA = sm;             // [2][TILE]
  uint16_t* sB = sm + 2 * TILE;  // [2][TILE]
  u8 ra[2], rb[2];
#pragma unroll
  for (int p = 0; p < 2; p++) {
    ra[p] = *reinterpret_cast<const u8*>(ga[p]);
    rb[p] = *reinterpret_cast<const u8*>(gb[p]);
  }
#pragma unroll
  for (int p = 0; p < 2; p++) {
    *reinterpret_cast<u8*>(sA + sa[p]) = ra[p];
    *reinterpret_cast<u8*>(sB + sb[p]) = rb[p];
  }
  __syncthreads();

  const int nch = K / BK;
  for (int ch = 0; ch < nch; ch++) {
    const int cur = ch & 1;
    const bool more = ch + 1 < nch;
    if (more) {
      const int ko = (ch + 1) * BK;
#pragma unroll
      for (int p = 0; p < 2; p++) {
        ra[p] = *reinterpret_cast<const u8*>(ga[p] + ko);
        rb[p] = *reinterpret_cast<const u8*>(gb[p] + ko);
      }
    }
    const uint16_t* cA = sA + cur * TILE;
    const uint16_t* cB = sB + cur * TILE;
    u8 a[MT], b[NF];
#pragma unroll
    for (int t = 0; t < MT; t++) a[t] = *reinterpret_cast<const u8*>(cA + fa[t]);
#pragma unroll
    for (int f = 0; f < NF; f++) b[f] = *reinterpret_cast<const u8*>(cB + fb[f]);
#pragma unroll
    for (int s = 0; s < 2; s++)
#pragma unroll
      for (int t = 0; t < MT; t++) {
        const u4 af = s ? hi4(a[t]) : lo4(a[t]);
#pragma unroll
        for (int f = 0; f < NF; f++)
          acc[t][f] = __builtin_hcu_mmac_f32_16x16x16_bf16(af, s ? hi4(b[f]) : lo4(b[f]), acc[t][f]);
      }
    if (more) {
      uint16_t* nA = sA + (cur ^ 1) * TILE;
      uint16_t* nB = sB + (cur ^ 1) * TILE;
#pragma unroll
      for (int p = 0; p < 2; p++) {
        *reinterpret_cast<u8*>(nA + sa[p]) = ra[p];
        *reinterpret_cast<u8*>(nB + sb[p]) = rb[p];
      }
    }
    __syncthreads();
  }

  // Epilogue: acc[t][f][i] = C[wave row 16t + c][tile f col g + 4i] -> LDS tile -> 16 B stores.
  if (UP) {
    // gate tile f (0,1) pairs with up tile f + 2; output col = 32wn + 16f + g + 4i
#pragma unroll
    for (int t = 0; t < MT; t++)
#pragma unroll
      for (int f = 0; f < 2; f++)
#pragma unroll
        for (int i = 0; i < 4; i++) {
          // sgl_hip act_and_mul<silu>: gate/up rounded to bf16, silu in fp32 rounded to bf16, times up
          const float gt = bf2f(f2bf(acc[t][f][i])), up = bf2f(f2bf(acc[t][f + 2][i]));
          const float v = bf2f(f2bf(gt / (1.f + expf(-gt)))) * up;
          sm[(wm * 64 + 16 * t + c) * LDC_UP + wn * 32 + 16 * f + g + 4 * i] = f2bf(v);
        }
  } else {
    float w[MT];
#pragma unroll
    for (int t = 0; t < MT; t++) {
      const int id = sorted_ids[mblk * BM + wm * 64 + 16 * t + c];
      w[t] = id < numel ? topk_w[id] : 0.f;
    }
#pragma unroll
    for (int t = 0; t < MT; t++)
#pragma unroll
      for (int f = 0; f < NF; f++)
#pragma unroll
        for (int i = 0; i < 4; i++)
          sm[(wm * 64 + 16 * t + c) * LDC_DN + wn * 64 + 16 * f + g + 4 * i] = f2bf(acc[t][f][i] * w[t]);
  }
  __syncthreads();
  constexpr int CW = UP ? BN / 2 : BN, LDC = UP ? LDC_UP : LDC_DN, SEG = CW / 8;
  const int col0 = UP ? blockIdx.x * (BN / 2) : brow0;
#pragma unroll
  for (int q = tid; q < BM * SEG; q += 256) {
    const int r = q / SEG, s = q % SEG;
    const int id = sorted_ids[mblk * BM + r];
    if (id < numel)
      *reinterpret_cast<u8*>(C + (size_t)id * ncol + col0 + 8 * s) =
          *reinterpret_cast<const u8*>(sm + r * LDC + 8 * s);
  }
}

// up = 1 for the fused-SwiGLU up GEMM; nblk = number of BM blocks covering sorted_ids (grid y).
extern "C" int welm_moe_gemm2(int up, const void* A, const void* W, void* C, const void* sid, const void* eid,
                              const void* ntpp, const void* tw, int numel, int topk, int K, int NB, int ncol,
                              int nblk, void* stream) {
  if (K % BK || NB % BN) return -1;
  dim3 grid(NB / BN, nblk);
  if (up)
    hipLaunchKernelGGL(moe_gemm2<true>, grid, dim3(256), 0, (hipStream_t)stream, (const uint16_t*)A,
                       (const uint16_t*)W, (uint16_t*)C, (const int32_t*)sid, (const int32_t*)eid,
                       (const int32_t*)ntpp, (const float*)tw, numel, topk, K, NB, ncol);
  else
    hipLaunchKernelGGL(moe_gemm2<false>, grid, dim3(256), 0, (hipStream_t)stream, (const uint16_t*)A,
                       (const uint16_t*)W, (uint16_t*)C, (const int32_t*)sid, (const int32_t*)eid,
                       (const int32_t*)ntpp, (const float*)tw, numel, topk, K, NB, ncol);
  return (int)hipGetLastError();
}
