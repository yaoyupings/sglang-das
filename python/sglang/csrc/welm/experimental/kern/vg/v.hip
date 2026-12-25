#include <hip/hip_runtime.h>
#define N 400
__global__ void __launch_bounds__(256,1) k(float* out, const float* in, int it) {
  float a[N];
  #pragma unroll
  for (int i = 0; i < N; ++i) a[i] = in[threadIdx.x + i];
  for (int j = 0; j < it; ++j) {
    #pragma unroll
    for (int i = 0; i < N; ++i) a[i] = a[i] * a[(i + 1) % N] + 1.0f;
  }
  float s = 0;
  #pragma unroll
  for (int i = 0; i < N; ++i) s += a[i];
  out[threadIdx.x] = s;
}
int main() {
  float *o, *i; hipMalloc(&o, 4096 * 4); hipMalloc(&i, 4096 * 4); hipMemset(i, 0, 4096*4);
  hipLaunchKernelGGL(k, dim3(1), dim3(256), 0, 0, o, i, 10); hipError_t e = hipDeviceSynchronize();
  printf("run %s\n", hipGetErrorString(e)); return 0;
}
