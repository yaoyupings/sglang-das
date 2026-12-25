#include <hip/hip_runtime.h>
extern "C" __global__ void k(const int* in, float* out) {
  int v = in[threadIdx.x];
  out[threadIdx.x*4+0] = __builtin_hcu_cvt_f32_fp8(v, false, 0, 0);
  out[threadIdx.x*4+1] = __builtin_hcu_cvt_f32_fp8(v, false, 0, 1);
  out[threadIdx.x*4+2] = __builtin_hcu_cvt_f32_fp8(v, false, 0, 2);
  out[threadIdx.x*4+3] = __builtin_hcu_cvt_f32_fp8(v, false, 0, 3);
}
