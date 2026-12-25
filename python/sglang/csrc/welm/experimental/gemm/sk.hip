// Skinny bf16 GEMM for decode-sized M (<= 128): Y[M,N] = X[M,K] @ W[N,K]^T.
// Block = NW waves sharing one 16*NF column tile; waves split K into 64-wide
// chunks (interleaved), partials reduced through LDS. mmac 16x16x16 bf16 with a
// K permutation inside each 64-chunk so A and B are both loaded with 2x16-byte
// loads per lane: k-step s, lane (c,g), elem i -> k = 16g + 4s + i.
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef float f4 __attribute__((ext_vector_type(4)));
typedef unsigned short u4 __attribute__((__vector_size__(4 * sizeof(unsigned short))));
typedef unsigned short u8 __attribute__((__vector_size__(8 * sizeof(unsigned short))));

template <int MT, int NF, int NW>
__global__ __launch_bounds__(64 * NW) void skinny_bf16(const uint16_t* __restrict__ X,
                                                        const uint16_t* __restrict__ W,
                                                        uint16_t* __restrict__ Y, int M, int N, int K,
                                                        int sx, int sy) {
  const int wave = threadIdx.x >> 6, lane = threadIdx.x & 63, c = lane & 15, g = lane >> 4;
  const int n0 = blockIdx.x * (16 * NF);
  const uint16_t* wp[NF];
#pragma unroll
  for (int f = 0; f < NF; f++) {
    int r = min(n0 + 16 * f + c, N - 1);
    wp[f] = W + (size_t)r * K + 16 * g;
  }
  const uint16_t* xp[MT];
#pragma unroll
  for (int t = 0; t < MT; t++) {
    int r = min(16 * t + c, M - 1);
    xp[t] = X + (size_t)r * sx + 16 * g;
  }
  f4 acc[MT][NF];
#pragma unroll
  for (int t = 0; t < MT; t++)
#pragma unroll
    for (int f = 0; f < NF; f++) acc[t][f] = f4{0.f, 0.f, 0.f, 0.f};

  const int nch = K >> 6;
#pragma unroll 2
  for (int ch = wave; ch < nch; ch += NW) {
    const int ko = ch << 6;
    u8 b[NF][2], a[MT][2];
#pragma unroll
    for (int f = 0; f < NF; f++) {
      b[f][0] = *reinterpret_cast<const u8*>(wp[f] + ko);
      b[f][1] = *reinterpret_cast<const u8*>(wp[f] + ko + 8);
    }
#pragma unroll
    for (int t = 0; t < MT; t++) {
      a[t][0] = *reinterpret_cast<const u8*>(xp[t] + ko);
      a[t][1] = *reinterpret_cast<const u8*>(xp[t] + ko + 8);
    }
#pragma unroll
    for (int s = 0; s < 4; s++) {
#pragma unroll
      for (int t = 0; t < MT; t++) {
        u8 av = a[t][s >> 1];
        u4 af = (s & 1) ? u4{av[4], av[5], av[6], av[7]} : u4{av[0], av[1], av[2], av[3]};
#pragma unroll
        for (int f = 0; f < NF; f++) {
          u8 bv = b[f][s >> 1];
          u4 bf = (s & 1) ? u4{bv[4], bv[5], bv[6], bv[7]} : u4{bv[0], bv[1], bv[2], bv[3]};
          acc[t][f] = __builtin_hcu_mmac_f32_16x16x16_bf16(af, bf, acc[t][f]);
        }
      }
    }
  }

  // LDS reduction across waves: tree over NW (power of 2). Buffer holds NW/2 partials.
  constexpr int TS = MT * 16 * NF * 16;  // floats per partial
  constexpr int NB0 = (NW > 1 ? NW / 2 : 1), NBC = 16384 / TS, NBUF = NB0 < NBC ? NB0 : NBC;
  __shared__ float red[NBUF * TS];
#pragma unroll
  for (int half = NW / 2; half >= 1; half >>= 1) {
#pragma unroll
    for (int base = 0; base < half; base += NBUF) {
      if (wave >= half + base && wave < half + base + NBUF) {
        float* p = red + (wave - half - base) * TS;
#pragma unroll
        for (int t = 0; t < MT; t++)
#pragma unroll
          for (int f = 0; f < NF; f++)
#pragma unroll
            for (int i = 0; i < 4; i++) p[(16 * t + c) * (16 * NF) + 16 * f + g + 4 * i] = acc[t][f][i];
      }
      __syncthreads();
      if (wave >= base && wave < base + NBUF) {
        const float* p = red + (wave - base) * TS;
#pragma unroll
        for (int t = 0; t < MT; t++)
#pragma unroll
          for (int f = 0; f < NF; f++)
#pragma unroll
            for (int i = 0; i < 4; i++) acc[t][f][i] += p[(16 * t + c) * (16 * NF) + 16 * f + g + 4 * i];
      }
      __syncthreads();
    }
  }
  if (wave == 0) {
#pragma unroll
    for (int t = 0; t < MT; t++) {
      int m = 16 * t + c;
      if (m < M) {
#pragma unroll
        for (int f = 0; f < NF; f++)
#pragma unroll
          for (int i = 0; i < 4; i++) {
            int n = n0 + 16 * f + g + 4 * i;
            if (n < N) {
              uint32_t u = __float_as_uint(acc[t][f][i]);
              u += 0x7fff + ((u >> 16) & 1);  // RNE (no NaN expected)
              Y[(size_t)m * sy + n] = (uint16_t)(u >> 16);
            }
          }
      }
    }
  }
}

#define INST(MT, NF, NW)                                                                     \
  if (mt == MT && nf == NF && nw == NW) {                                                    \
    hipLaunchKernelGGL((skinny_bf16<MT, NF, NW>), dim3((N + 16 * NF - 1) / (16 * NF)),       \
                       dim3(64 * NW), 0, (hipStream_t)stream, (const uint16_t*)X,            \
                       (const uint16_t*)W, (uint16_t*)Y, M, N, K, sx, sy);                   \
    return 0;                                                                                \
  }
#define INST_NW(MT, NF) INST(MT, NF, 2) INST(MT, NF, 4) INST(MT, NF, 8)
#define INST_NF(MT) INST_NW(MT, 1) INST_NW(MT, 2) INST_NW(MT, 4)

extern "C" int skinny_bf16_launch(const void* X, const void* W, void* Y, int M, int N, int K, int sx,
                                  int sy, int nf, int nw, void* stream) {
  if (K % 64 || M < 1 || M > 128) return -1;
  int mt = (M + 15) / 16;
  INST_NF(1) INST_NF(2) INST_NF(3) INST_NF(4) INST_NF(5) INST_NF(6) INST_NF(7) INST_NF(8)
  return -2;
}
