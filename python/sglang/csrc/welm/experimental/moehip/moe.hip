// WeLM bf16 grouped MoE GEMMs on gfx938 (mmac 16x16x16 bf16), drop-in for sglang's
// invoke_fused_moe_kernel on the moe_align_block_size layout (sorted_token_ids / expert_ids,
// blocks of BM rows that all belong to one expert; ids >= numel are padding).
//
// UP   : C1[id, j] = silu(x[id/topk] . W1[e, 2j]) * (x[id/topk] . W1[e, 2j+1])  j < N (W1 = [E, 2N, K],
//        gate/up rows interleaved by unquant.py for the fused-SwiGLU path)
// DOWN : C2[id, h] = w[id] * (C1[id] . W2[e, h])                                       (W2 = [E, H, N])
// Both are "row . row" products (A and B are K-contiguous), so each lane loads 16 contiguous
// bf16 per 64-wide K chunk and uses them as 4 mmac k-steps with the permutation
// k = 16g + 4s + i (applied identically to A and B, so the dot product is unchanged).
// mmac lane layout (lane l, c = l % 16, g = l / 16): A[m=c][k=4g+i], B[k=4g+i][n=c], C[m=c][n=g+4i].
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

// Block: WM x WN waves; wave tile = (16*MT) rows x (16*NF) B-rows.
// UP: the wave's NF B-row tiles are NF/2 gate tiles followed by the matching NF/2 up tiles.
template <bool UP, int MT, int NF, int WM, int WN>
__global__ __launch_bounds__(64 * WM * WN) void moe_gemm(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ W, uint16_t* __restrict__ C,
    const int32_t* __restrict__ sorted_ids, const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ ntpp, const float* __restrict__ topk_w, int numel, int topk, int K,
    int NB,      // B rows per expert used by this launch: UP 2N, DOWN H
    int ncol) {  // output columns: UP N, DOWN H
  constexpr int BM = 16 * MT * WM;
  constexpr int BCOL = UP ? 8 * NF * WN : 16 * NF * WN;  // output columns per block
  const int wave = threadIdx.x >> 6, lane = threadIdx.x & 63, c = lane & 15, g = lane >> 4;
  const int wm = wave / WN, wn = wave % WN;
  const int mblk = blockIdx.y;
  if (mblk * BM >= *ntpp) return;
  const int e = expert_ids[mblk];
  if (e < 0) return;
  const int col0 = blockIdx.x * BCOL;

  // A row pointers (gathered tokens) for this lane's MT row tiles.
  const uint16_t* ap[MT];
  int ids[MT];
#pragma unroll
  for (int t = 0; t < MT; t++) {
    int id = sorted_ids[mblk * BM + wm * 16 * MT + 16 * t + c];
    ids[t] = id;
    int row = id < numel ? (UP ? id / topk : id) : 0;
    ap[t] = A + (size_t)row * K + 16 * g;
  }
  // B row pointers: NF tiles of 16 rows.
  const uint16_t* bp[NF];
  const uint16_t* Wb = W + (size_t)e * NB * K;
#pragma unroll
  for (int f = 0; f < NF; f++) {
    int r;
    if (UP) {
      int half = NF / 2;
      int j = col0 + wn * 8 * NF + 16 * (f % half) + c;  // output col
      r = 2 * j + (f < half ? 0 : 1);                    // W13 rows interleaved: gate 2j, up 2j+1
    } else {
      r = col0 + wn * 16 * NF + 16 * f + c;
    }
    bp[f] = Wb + (size_t)r * K + 16 * g;
  }

  f4 acc[MT][NF];
#pragma unroll
  for (int t = 0; t < MT; t++)
#pragma unroll
    for (int f = 0; f < NF; f++) acc[t][f] = f4{0.f, 0.f, 0.f, 0.f};

  const int nch = K >> 6;
  u8 a[MT][2], b[NF][2];
#pragma unroll
  for (int t = 0; t < MT; t++) {
    a[t][0] = *reinterpret_cast<const u8*>(ap[t]);
    a[t][1] = *reinterpret_cast<const u8*>(ap[t] + 8);
  }
#pragma unroll
  for (int f = 0; f < NF; f++) {
    b[f][0] = *reinterpret_cast<const u8*>(bp[f]);
    b[f][1] = *reinterpret_cast<const u8*>(bp[f] + 8);
  }
  for (int ch = 0; ch < nch; ch++) {
    u8 an[MT][2], bn[NF][2];
    const int ko = (ch + 1 < nch ? ch + 1 : ch) << 6;  // prefetch next chunk
#pragma unroll
    for (int t = 0; t < MT; t++) {
      an[t][0] = *reinterpret_cast<const u8*>(ap[t] + ko);
      an[t][1] = *reinterpret_cast<const u8*>(ap[t] + ko + 8);
    }
#pragma unroll
    for (int f = 0; f < NF; f++) {
      bn[f][0] = *reinterpret_cast<const u8*>(bp[f] + ko);
      bn[f][1] = *reinterpret_cast<const u8*>(bp[f] + ko + 8);
    }
#pragma unroll
    for (int s = 0; s < 4; s++) {
#pragma unroll
      for (int t = 0; t < MT; t++) {
        u4 af = (s & 1) ? hi4(a[t][s >> 1]) : lo4(a[t][s >> 1]);
#pragma unroll
        for (int f = 0; f < NF; f++) {
          u4 bf = (s & 1) ? hi4(b[f][s >> 1]) : lo4(b[f][s >> 1]);
          acc[t][f] = __builtin_hcu_mmac_f32_16x16x16_bf16(af, bf, acc[t][f]);
        }
      }
    }
#pragma unroll
    for (int t = 0; t < MT; t++) { a[t][0] = an[t][0]; a[t][1] = an[t][1]; }
#pragma unroll
    for (int f = 0; f < NF; f++) { b[f][0] = bn[f][0]; b[f][1] = bn[f][1]; }
  }

  // Epilogue. acc[t][f][i] = row (16t + c), B-row tile f, local col (g + 4i).
#pragma unroll
  for (int t = 0; t < MT; t++) {
    const int id = ids[t];
    if (id >= numel) continue;
    uint16_t* crow = C + (size_t)id * ncol;
    if (UP) {
      constexpr int half = NF / 2;
#pragma unroll
      for (int f = 0; f < half; f++)
#pragma unroll
        for (int i = 0; i < 4; i++) {
          // bf16-round gate/up like the Triton kernel's bf16 matmul output before SwiGLU
          float gt = bf2f(f2bf(acc[t][f][i])), up = bf2f(f2bf(acc[t][f + half][i]));
          // sgl_hip act_and_mul<silu>: silu in fp32, rounded to bf16, times up, rounded
          float v = bf2f(f2bf(gt / (1.f + expf(-gt)))) * up;
          int j = col0 + wn * 8 * NF + 16 * f + g + 4 * i;
          crow[j] = f2bf(v);
        }
    } else {
      const float w = topk_w[id];
#pragma unroll
      for (int f = 0; f < NF; f++)
#pragma unroll
        for (int i = 0; i < 4; i++) {
          int h = col0 + wn * 16 * NF + 16 * f + g + 4 * i;
          crow[h] = f2bf(acc[t][f][i] * w);
        }
    }
  }
}

#define L(UP, MT, NF, WM, WN)                                                                        \
  if (cfg == (UP * 10000 + MT * 1000 + NF * 100 + WM * 10 + WN)) {                                    \
    constexpr int BM = 16 * MT * WM, BCOL = UP ? 8 * NF * WN : 16 * NF * WN;                          \
    if (bm != BM || ncol % BCOL) return -3;                                                           \
    hipLaunchKernelGGL((moe_gemm<UP, MT, NF, WM, WN>), dim3(ncol / BCOL, nblk), dim3(64 * WM * WN), 0, \
                       (hipStream_t)stream, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C,     \
                       (const int32_t*)sid, (const int32_t*)eid, (const int32_t*)ntpp,               \
                       (const float*)tw, numel, topk, K, NB, ncol);                                   \
    return (int)hipGetLastError();                                                                    \
  }

// cfg = UP*10000 + MT*1000 + NF*100 + WM*10 + WN; nblk = max number of BM blocks (grid y).
extern "C" int welm_moe_gemm(int cfg, int bm, const void* A, const void* W, void* C, const void* sid,
                             const void* eid, const void* ntpp, const void* tw, int numel, int topk,
                             int K, int NB, int ncol, int nblk, void* stream) {
  if (K % 64) return -1;
  // UP (N = 128 or 256 per rank)
  L(1, 4, 4, 2, 2) L(1, 4, 8, 2, 1) L(1, 2, 8, 2, 2) L(1, 4, 8, 1, 2) L(1, 2, 8, 4, 1) L(1, 4, 4, 2, 4)
  L(1, 2, 4, 4, 2) L(1, 4, 8, 2, 2)
  // DOWN
  L(0, 4, 4, 2, 2) L(0, 2, 4, 2, 2) L(0, 4, 2, 2, 2) L(0, 4, 4, 1, 4) L(0, 2, 8, 2, 2) L(0, 4, 4, 2, 1)
  L(0, 2, 4, 4, 2) L(0, 4, 8, 2, 1)
  return -2;
}
