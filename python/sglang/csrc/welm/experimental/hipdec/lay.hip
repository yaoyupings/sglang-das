#include <hip/hip_runtime.h>
typedef _Float16 h4 __attribute__((ext_vector_type(4)));
typedef float f4 __attribute__((ext_vector_type(4)));
// A,B given as per-lane 4-element arrays [64][4] fp16; C out [64][4] f32
__global__ void lay(const _Float16* A, const _Float16* B, float* C){
  int l=threadIdx.x; h4 a,b; for(int i=0;i<4;i++){a[i]=A[l*4+i];b[i]=B[l*4+i];}
  f4 c={0,0,0,0}; c=__builtin_hcu_mmac_f32_16x16x16_f16(a,b,c);
  for(int i=0;i<4;i++) C[l*4+i]=c[i];
}
extern "C" void run_lay(const void* A,const void* B, void* C, hipStream_t s){
  hipLaunchKernelGGL(lay, dim3(1), dim3(64), 0, s, (const _Float16*)A,(const _Float16*)B,(float*)C);
}
