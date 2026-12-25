// WeLM bf16 MoE down GEMM on gfx938 (mmac 16x16x16 bf16) for K = N = 128 (TP4), drop-in for
// sglang's invoke_fused_moe_kernel(mul_routed_weight=True, top_k=1) on the moe_align_block_size layout.
//   C2[id, h] = w[id] * (C1[id] . W2[e, h])     C1 = [numel, 128], W2 = [E, H, 128], C2 = [numel, H]
// One block per 128-row expert block keeps its whole A tile (128 x 128) in LDS and walks all H in
// 128-wide tiles; the next W2 tile is prefetched into registers while the current one is used.
// Wave tile 64 x 64 (2 x 2 waves). In K quarter kk lane (c, g) holds k = 32kk + 8g + [0, 8) as one
// 16 B LDS read; mmac step s takes k = 32kk + 8g + 4s + i (same for A and B).
// Weight-row permutation: lane c of tile f' of a tile pair is weight row 8 (c & 3) + 4 f' + (c >> 2),
// so after the mmacs (C[m=c][n=g+4i]) lane (c, g) holds 8 consecutive h and writes 16 B at once.
#include <hip/hip_runtime.h>
#include <stdint.h>
#ifndef DBG
#define DBG 0
#endif

typedef float f4 __attribute__((ext_vector_type(4)));
typedef unsigned short u4 __attribute__((__vector_size__(4 * sizeof(unsigned short))));
typedef unsigned short u8 __attribute__((__vector_size__(8 * sizeof(unsigned short))));

__device__ __forceinline__ uint16_t f2bf(float x) {
  uint32_t u = __float_as_uint(x);
  u += 0x7fff + ((u >> 16) & 1);
  return (uint16_t)(u >> 16);
}
__device__ __forceinline__ u4 lo4(const u8& v) { return u4{v[0], v[1], v[2], v[3]}; }
__device__ __forceinline__ u4 hi4(const u8& v) { return u4{v[4], v[5], v[6], v[7]}; }
// Workgroup barrier that only orders LDS: __syncthreads() also waits for outstanding global stores
// (vmcnt(0)), which stalls every h-tile on the previous tile's output writes.
__device__ __forceinline__ void lds_barrier() { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); }
__device__ __forceinline__ u8 ld8(const uint16_t* p) { return *reinterpret_cast<const u8*>(p); }

constexpr int BM = 128, KD = 128, BH = 128, MT = 4, NF = 4;
constexpr int ROW = KD;  // LDS row = 16 chunks of 16 B
// A rows: chunk q at q ^ (r & 7). B rows are read in permuted order (8 lanes of a phase see rows
// {0,8,16,24,1,9,17,25} + const), so their key mixes bits 3-4 with bit 0.
__device__ __forceinline__ int swa(int r, int q) { return r * ROW + 8 * (q ^ (r & 7)); }
__device__ __forceinline__ int swb(int r, int q) { return r * ROW + 8 * (q ^ (((r >> 3) & 3) | ((r & 1) << 2))); }

__global__ __launch_bounds__(256) void moe_down4(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ W, uint16_t* __restrict__ C,
    const int32_t* __restrict__ sorted_ids, const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ ntpp, const float* __restrict__ topk_w, int numel, int H) {
  __shared__ __attribute__((aligned(16))) uint16_t sA[BM * ROW];
  __shared__ __attribute__((aligned(16))) uint16_t sB[BH * ROW];
  const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63, c = lane & 15, g = lane >> 4;
  const int wm = wave >> 1, wn = wave & 1;
  const int mblk = blockIdx.x;
  if (mblk * BM >= *ntpp) return;
  const int e = expert_ids[mblk];
  if (e < 0) return;

  // Global -> LDS: 16 threads per 256 B row, rows tid/16 + 16p, p < 8.
  const int lr = tid >> 4, lq = tid & 15;
  {
    u8 ra[8];
#pragma unroll
    for (int p = 0; p < 8; p++) {
      const int id = sorted_ids[mblk * BM + lr + 16 * p];
      ra[p] = ld8(A + (size_t)(id < numel ? id : 0) * KD + 8 * lq);
    }
#pragma unroll
    for (int p = 0; p < 8; p++) *reinterpret_cast<u8*>(sA + swa(lr + 16 * p, lq)) = ra[p];
  }
  const uint16_t* gb = W + (size_t)e * H * KD + (size_t)lr * KD + 8 * lq;  // + (h0 + 16p) * KD
  u8 rb[8];
#pragma unroll
  for (int p = 0; p < 8; p++) rb[p] = ld8(gb + 16 * p * KD);
#pragma unroll
  for (int p = 0; p < 8; p++) *reinterpret_cast<u8*>(sB + swb(lr + 16 * p, lq)) = rb[p];

  int ids[MT];
  float w[MT];
#pragma unroll
  for (int t = 0; t < MT; t++) {
    ids[t] = sorted_ids[mblk * BM + wm * 64 + 16 * t + c];
    w[t] = ids[t] < numel ? topk_w[ids[t]] : 0.f;
  }
  const int pc = 8 * (c & 3) + (c >> 2);
  __syncthreads();

  const int nh = H / BH;
  for (int ht = 0; ht < nh; ht++) {
    const bool more = ht + 1 < nh;
    if (more && !(DBG & 2)) {
#pragma unroll
      for (int p = 0; p < 8; p++) rb[p] = ld8(gb + (size_t)((ht + 1) * BH + 16 * p) * KD);
    }
    f4 acc[MT][NF];
#pragma unroll
    for (int t = 0; t < MT; t++)
#pragma unroll
      for (int f = 0; f < NF; f++) acc[t][f] = f4{0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {
      u8 a[MT], b[NF];
#pragma unroll
      for (int t = 0; t < MT; t++) a[t] = ld8(sA + swa(wm * 64 + 16 * t + c, 4 * kk + g));
#pragma unroll
      for (int f = 0; f < NF; f++) b[f] = ld8(sB + swb(wn * 64 + 32 * (f >> 1) + 4 * (f & 1) + pc, 4 * kk + g));
#pragma unroll
      for (int s = 0; s < 2; s++)
#pragma unroll
        for (int t = 0; t < MT; t++) {
          const u4 af = s ? hi4(a[t]) : lo4(a[t]);
#pragma unroll
          for (int f = 0; f < NF; f++)
            if (DBG & 4) acc[t][f][0] += (float)(af[0] ^ b[f][s]);
            else acc[t][f] = __builtin_hcu_mmac_f32_16x16x16_bf16(af, s ? hi4(b[f]) : lo4(b[f]), acc[t][f]);
        }
    }
    // Epilogue: lane (c, g) row 16t + c, h = ht*128 + 64wn + 32q + 8g + [0, 8).
#pragma unroll
    for (int t = 0; t < MT; t++) {
      if (ids[t] >= numel || (DBG & 1)) continue;
      uint16_t* crow = C + (size_t)ids[t] * H + ht * BH + wn * 64 + 8 * g;
#pragma unroll
      for (int q = 0; q < 2; q++) {
        u8 o;
#pragma unroll
        for (int j = 0; j < 8; j++) o[j] = f2bf(acc[t][2 * q + (j >> 2)][j & 3] * w[t]);
        *reinterpret_cast<u8*>(crow + 32 * q) = o;
      }
    }
    if (more) {
      lds_barrier();  // all waves done reading sB
#pragma unroll
      for (int p = 0; p < 8; p++) *reinterpret_cast<u8*>(sB + swb(lr + 16 * p, lq)) = rb[p];
      lds_barrier();
    }
  }
}

// nblk = number of 128-row blocks covering sorted_ids.
extern "C" int welm_moe_down4(const void* A, const void* W, void* C, const void* sid, const void* eid,
                              const void* ntpp, const void* tw, int numel, int K, int H, int nblk, void* stream) {
  if (K != KD || H % BH) return -1;
  hipLaunchKernelGGL(moe_down4, dim3(nblk), dim3(256), 0, (hipStream_t)stream, (const uint16_t*)A,
                     (const uint16_t*)W, (uint16_t*)C, (const int32_t*)sid, (const int32_t*)eid,
                     (const int32_t*)ntpp, (const float*)tw, numel, H);
  return (int)hipGetLastError();
}
