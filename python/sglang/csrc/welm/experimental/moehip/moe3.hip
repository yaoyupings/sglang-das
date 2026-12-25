// WeLM bf16 grouped MoE GEMMs on gfx938 (mmac 16x16x16 bf16), drop-in for sglang's
// invoke_fused_moe_kernel on the moe_align_block_size layout (sorted_token_ids / expert_ids,
// blocks of 128 rows that all belong to one expert; ids >= numel are padding).
//
// UP   : C1[id, j] = silu(x[id/topk] . W1[e, 2j]) * (x[id/topk] . W1[e, 2j+1])  j < N (W1 = [E, 2N, K],
//        gate/up rows interleaved by unquant.py for the fused-SwiGLU path)
// DOWN : C2[id, h] = w[id] * (C1[id] . W2[e, h])                                (W2 = [E, H, N])
//
// Block: 128 token rows, 4 waves (2 x 2), wave tile 64 rows x 64 weight rows, K chunk 64.
// - Tokens (A, gathered) go global -> LDS (XOR-swizzled, double-buffered) -> registers.
// - Weights (B) go straight from global into registers, prefetched one chunk ahead: the 4 waves
//   of a block only share B pairwise (through L1), and skipping LDS halves LDS traffic.
// - k permutation: in K half hh of a chunk, lane (c, g) holds k = 32hh + 8g + [0, 8) as one 16 B
//   load; mmac step s takes k = 32hh + 8g + 4s + i (same for A and B, dot product unchanged).
// - Weight-row permutation: lane c of tile f' in a tile pair maps to output column
//   8 (c & 3) + 4 f' + (c >> 2), so after the mmacs (C[m=c][n=g+4i]) lane (c, g) holds 8
//   consecutive output columns 8g..8g+7 of a 32-column pair and stores them as one 16 B write.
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
__device__ __forceinline__ u8 ld8(const uint16_t* p) { return *reinterpret_cast<const u8*>(p); }

constexpr int BM = 128, BK = 64, MT = 4, NF = 4;
constexpr int TILE = BM * BK;
// 16 B chunk q of LDS row r sits at chunk q ^ (r & 7): the 8 rows of one b128 read phase hit
// distinct bank groups.
__device__ __forceinline__ int swz(int r, int q) { return r * BK + 8 * (q ^ (r & 7)); }

template <bool UP>
__global__ __launch_bounds__(256) void moe_gemm3(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ W, uint16_t* __restrict__ C,
    const int32_t* __restrict__ sorted_ids, const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ ntpp, const float* __restrict__ topk_w, int numel, int topk, int K,
    int NB,      // weight rows per expert: UP 2N, DOWN H
    int ncol) {  // output columns: UP N, DOWN H
  __shared__ __attribute__((aligned(16))) uint16_t sA[2 * TILE];
  const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63, c = lane & 15, g = lane >> 4;
  const int wm = wave >> 1, wn = wave & 1;
  const int mblk = blockIdx.y;
  if (mblk * BM >= *ntpp) return;
  const int e = expert_ids[mblk];
  if (e < 0) return;
  // Output columns of this wave: UP 32 (one gate pair + one up pair), DOWN 64 (two pairs).
  const int wcol0 = blockIdx.x * (UP ? 64 : 128) + wn * (UP ? 32 : 64);

  // A: global -> LDS, 8 threads per 128 B row segment, rows tid/8 + 32p.
  const int lr = tid >> 3, lq = tid & 7;
  const uint16_t* ga[4];
  int sa[4];
#pragma unroll
  for (int p = 0; p < 4; p++) {
    const int r = lr + 32 * p;
    const int id = sorted_ids[mblk * BM + r];
    const int row = id < numel ? (UP ? id / topk : id) : 0;
    ga[p] = A + (size_t)row * K + 8 * lq;
    sa[p] = swz(r, lq);
  }
  // B: weight row for lane c of tile f.
  const uint16_t* gb[NF];
  const int pc = 8 * (c & 3) + (c >> 2);
#pragma unroll
  for (int f = 0; f < NF; f++) {
    int r;
    if (UP) r = 2 * (wcol0 + pc + 4 * (f & 1)) + (f >> 1);  // tiles 0,1 gate, 2,3 up
    else r = wcol0 + 32 * (f >> 1) + pc + 4 * (f & 1);
    gb[f] = W + ((size_t)e * NB + r) * K + 8 * g;
  }
  int fa[MT][2];
#pragma unroll
  for (int t = 0; t < MT; t++)
#pragma unroll
    for (int hh = 0; hh < 2; hh++) fa[t][hh] = swz(wm * 64 + 16 * t + c, 4 * hh + g);

  f4 acc[MT][NF];
#pragma unroll
  for (int t = 0; t < MT; t++)
#pragma unroll
    for (int f = 0; f < NF; f++) acc[t][f] = f4{0.f, 0.f, 0.f, 0.f};

  u8 ra[4], b[NF][2];
#pragma unroll
  for (int p = 0; p < 4; p++) ra[p] = ld8(ga[p]);
#pragma unroll
  for (int f = 0; f < NF; f++) { b[f][0] = ld8(gb[f]); b[f][1] = ld8(gb[f] + 32); }
#pragma unroll
  for (int p = 0; p < 4; p++) *reinterpret_cast<u8*>(sA + sa[p]) = ra[p];
  __syncthreads();

  const int nch = K / BK;
  for (int ch = 0; ch < nch; ch++) {
    const int cur = ch & 1;
    const bool more = ch + 1 < nch;
    u8 bn[NF][2];
    if (more) {
      const int ko = (ch + 1) * BK;
#pragma unroll
      for (int p = 0; p < 4; p++) ra[p] = ld8(ga[p] + ko);
#pragma unroll
      for (int f = 0; f < NF; f++) { bn[f][0] = ld8(gb[f] + ko); bn[f][1] = ld8(gb[f] + ko + 32); }
    }
    const uint16_t* cA = sA + cur * TILE;
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
      u8 a[MT];
#pragma unroll
      for (int t = 0; t < MT; t++) a[t] = ld8(cA + fa[t][hh]);
#pragma unroll
      for (int s = 0; s < 2; s++)
#pragma unroll
        for (int t = 0; t < MT; t++) {
          const u4 af = s ? hi4(a[t]) : lo4(a[t]);
#pragma unroll
          for (int f = 0; f < NF; f++)
            acc[t][f] = __builtin_hcu_mmac_f32_16x16x16_bf16(af, s ? hi4(b[f][hh]) : lo4(b[f][hh]), acc[t][f]);
        }
    }
    if (more) {
      uint16_t* nA = sA + (cur ^ 1) * TILE;
#pragma unroll
      for (int p = 0; p < 4; p++) *reinterpret_cast<u8*>(nA + sa[p]) = ra[p];
#pragma unroll
      for (int f = 0; f < NF; f++) { b[f][0] = bn[f][0]; b[f][1] = bn[f][1]; }
    }
    __syncthreads();
  }

  // Epilogue straight from registers: lane (c, g) row 16t + c, columns 8g..8g+7 of each pair.
#pragma unroll
  for (int t = 0; t < MT; t++) {
    const int id = sorted_ids[mblk * BM + wm * 64 + 16 * t + c];
    if (id >= numel) continue;
    uint16_t* crow = C + (size_t)id * ncol + wcol0 + 8 * g;
    if (UP) {
      u8 o;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        // sgl_hip act_and_mul<silu>: gate/up rounded to bf16, silu in fp32 rounded to bf16, times up
        const float gt = bf2f(f2bf(acc[t][j >> 2][j & 3])), up = bf2f(f2bf(acc[t][2 + (j >> 2)][j & 3]));
        o[j] = f2bf(bf2f(f2bf(gt / (1.f + expf(-gt)))) * up);
      }
      *reinterpret_cast<u8*>(crow) = o;
    } else {
      const float w = topk_w[id];
#pragma unroll
      for (int q = 0; q < 2; q++) {
        u8 o;
#pragma unroll
        for (int j = 0; j < 8; j++) o[j] = f2bf(acc[t][2 * q + (j >> 2)][j & 3] * w);
        *reinterpret_cast<u8*>(crow + 32 * q) = o;
      }
    }
  }
}

// up = 1 for the fused-SwiGLU up GEMM; nblk = number of 128-row blocks covering sorted_ids (grid y).
extern "C" int welm_moe_gemm3(int up, const void* A, const void* W, void* C, const void* sid, const void* eid,
                              const void* ntpp, const void* tw, int numel, int topk, int K, int NB, int ncol,
                              int nblk, void* stream) {
  if (K % BK || ncol % (up ? 64 : 128)) return -1;
  dim3 grid(ncol / (up ? 64 : 128), nblk);
  if (up)
    hipLaunchKernelGGL(moe_gemm3<true>, grid, dim3(256), 0, (hipStream_t)stream, (const uint16_t*)A,
                       (const uint16_t*)W, (uint16_t*)C, (const int32_t*)sid, (const int32_t*)eid,
                       (const int32_t*)ntpp, (const float*)tw, numel, topk, K, NB, ncol);
  else
    hipLaunchKernelGGL(moe_gemm3<false>, grid, dim3(256), 0, (hipStream_t)stream, (const uint16_t*)A,
                       (const uint16_t*)W, (uint16_t*)C, (const int32_t*)sid, (const int32_t*)eid,
                       (const int32_t*)ntpp, (const float*)tw, numel, topk, K, NB, ncol);
  return (int)hipGetLastError();
}
