#include <hip/hip_runtime.h>
#include <stdint.h>
// read CP pages of K and V (16KB each) per block, 256 threads, xor reduce
template<int CP>
__global__ __launch_bounds__(256) void rd(const uint8_t* K, const uint8_t* V, const int* BT, int nbr, long pb, uint32_t* out){
  int b = blockIdx.x, sp = blockIdx.y; uint32_t x = 0;
  for (int i = 0; i < CP; i++) {
    int p = sp * CP + i; if (p >= nbr) break;
    long page = BT[b * nbr + p];
    const uint4* k = reinterpret_cast<const uint4*>(K + page * pb);
    const uint4* v = reinterpret_cast<const uint4*>(V + page * pb);
    for (int j = 0; j < 4; j++) { uint4 a = k[threadIdx.x + 256 * j], c = v[threadIdx.x + 256 * j]; x ^= a.x ^ a.y ^ a.z ^ a.w ^ c.x ^ c.y ^ c.z ^ c.w; }
  }
  if (x == 0x12345678) out[0] = x;
}
extern "C" void run_rd(int cp, int B, int nbr, const void* K, const void* V, const void* BT, long pb, void* out, hipStream_t s){
  dim3 grid(B, (nbr + cp - 1) / cp);
  if (cp == 1) hipLaunchKernelGGL(rd<1>, grid, dim3(256), 0, s, (const uint8_t*)K,(const uint8_t*)V,(const int*)BT,nbr,pb,(uint32_t*)out);
  if (cp == 4) hipLaunchKernelGGL(rd<4>, grid, dim3(256), 0, s, (const uint8_t*)K,(const uint8_t*)V,(const int*)BT,nbr,pb,(uint32_t*)out);
  if (cp == 8) hipLaunchKernelGGL(rd<8>, grid, dim3(256), 0, s, (const uint8_t*)K,(const uint8_t*)V,(const int*)BT,nbr,pb,(uint32_t*)out);
}
