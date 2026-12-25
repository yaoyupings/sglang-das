#include <hip/hip_runtime.h>
#include <stdint.h>
// NB pages per block, all loads of U pages issued before consuming
template<int CP, int U>
__global__ __launch_bounds__(256) void rd(const uint8_t* K, const uint8_t* V, const int* BT, int nbr, long pb, uint32_t* out){
  int b = blockIdx.x, sp = blockIdx.y; uint32_t x = 0;
  for (int i0 = 0; i0 < CP; i0 += U) {
    uint4 a[U][8];
#pragma unroll
    for (int u = 0; u < U; u++) {
      int p = sp * CP + i0 + u; if (p >= nbr) p = nbr - 1;
      long page = BT[b * nbr + p];
      const uint4* k = reinterpret_cast<const uint4*>(K + page * pb);
      const uint4* v = reinterpret_cast<const uint4*>(V + page * pb);
#pragma unroll
      for (int j = 0; j < 4; j++) { a[u][j] = k[threadIdx.x + 256 * j]; a[u][4 + j] = v[threadIdx.x + 256 * j]; }
    }
#pragma unroll
    for (int u = 0; u < U; u++)
#pragma unroll
      for (int j = 0; j < 8; j++) x ^= a[u][j].x ^ a[u][j].y ^ a[u][j].z ^ a[u][j].w;
  }
  if (x == 0x12345678) out[0] = x;
}
extern "C" void run_rd(int cp, int u, int B, int nbr, const void* K, const void* V, const void* BT, long pb, void* out, hipStream_t s){
  dim3 grid(B, (nbr + cp - 1) / cp);
#define R(C,UU) if (cp == C && u == UU) hipLaunchKernelGGL((rd<C,UU>), grid, dim3(256), 0, s, (const uint8_t*)K,(const uint8_t*)V,(const int*)BT,nbr,pb,(uint32_t*)out);
  R(1,1) R(4,1) R(4,2) R(4,4) R(8,1) R(8,2) R(8,4)
}
