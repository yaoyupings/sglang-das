#include <hip/hip_runtime.h>
#include <cstdio>
#define N 400
template<int X>
__device__ __forceinline__ void body(float* out, const float* in, int it) {
  float a[N];
  #pragma unroll
  for (int i = 0; i < N; ++i) a[i] = in[threadIdx.x + i] ;
  for (int j = 0; j < it; ++j) {
    #pragma unroll
    for (int i = 0; i < N; ++i) a[i] = a[i] * 0.999f + a[(i + 7) % N] * 0.001f + 0.5f;
  }
  float s = 0;
  #pragma unroll
  for (int i = 0; i < N; ++i) s += a[i] * (i + 1);
  out[threadIdx.x] = s;
}
__global__ void __launch_bounds__(256,1) k0(float* out, const float* in, int it) { body<0>(out, in, it); }
__global__ void __attribute__((target("512-vgprs"))) __launch_bounds__(256,1) k1(float* out, const float* in, int it) { body<1>(out, in, it); }
int main() {
  float *o, *i; hipMalloc(&o, 4096 * 4); hipMalloc(&i, 4096 * 4);
  float h[4096]; for (int j = 0; j < 4096; ++j) h[j] = (j % 13) * 0.1f; hipMemcpy(i, h, sizeof h, hipMemcpyHostToDevice);
  float r0[256], r1[256];
  hipLaunchKernelGGL(k0, dim3(1), dim3(256), 0, 0, o, i, 50); hipMemcpy(r0, o, 1024, hipMemcpyDeviceToHost);
  hipLaunchKernelGGL(k1, dim3(1), dim3(256), 0, 0, o, i, 50); hipError_t e = hipMemcpy(r1, o, 1024, hipMemcpyDeviceToHost);
  double md = 0; for (int j = 0; j < 256; ++j) md = fmax(md, fabs(r0[j] - r1[j]) / fabs(r0[j]));
  printf("%s maxrel %.3g  r0 %f r1 %f\n", hipGetErrorString(e), md, r0[5], r1[5]); return 0;
}
