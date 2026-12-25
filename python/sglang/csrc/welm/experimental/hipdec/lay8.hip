#include <hip/hip_runtime.h>
typedef float f4 __attribute__((ext_vector_type(4)));
typedef char c8 __attribute__((ext_vector_type(8)));
template<int LIT>
__global__ void lay8(const c8* A, const c8* B, float* C){
  int l=threadIdx.x; f4 c={0,0,0,0}; c=__builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(A[l],B[l],c,LIT,0);
  for(int i=0;i<4;i++) C[l*4+i]=c[i];
}
__global__ void cvt8(const float* x, int* o){
  int l=threadIdx.x; o[l]=__builtin_hcu_cvt_pk_fp8_f32(x[2*l], x[2*l+1], 0, false);
}
extern "C" void run_lay8(int lit, const void* A,const void* B, void* C, hipStream_t s){
  if (lit) hipLaunchKernelGGL(lay8<1>, dim3(1), dim3(64), 0, s, (const c8*)A,(const c8*)B,(float*)C);
  else hipLaunchKernelGGL(lay8<0>, dim3(1), dim3(64), 0, s, (const c8*)A,(const c8*)B,(float*)C);}
extern "C" void run_cvt8(const void* x, void* o, hipStream_t s){
  hipLaunchKernelGGL(cvt8, dim3(1), dim3(64), 0, s, (const float*)x,(int*)o);}
