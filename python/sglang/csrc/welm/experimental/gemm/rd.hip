#include <hip/hip_runtime.h>
__global__ __launch_bounds__(256) void rd(const uint4* __restrict__ p, size_t n, unsigned* out) {
  unsigned acc = 0;
  size_t stride = (size_t)gridDim.x * 256;
  size_t i = blockIdx.x * 256 + threadIdx.x;
#pragma unroll 4
  for (; i < n; i += stride) { uint4 v = p[i]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
  if (acc == 0x12345678) out[0] = acc;
}
extern "C" void rd_launch(const void* p, size_t n16, int blocks, void* out, void* s) {
  hipLaunchKernelGGL(rd, dim3(blocks), dim3(256), 0, (hipStream_t)s, (const uint4*)p, n16, (unsigned*)out);
}
