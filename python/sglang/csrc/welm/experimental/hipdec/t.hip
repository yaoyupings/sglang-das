#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
typedef _Float16 h2 __attribute__((ext_vector_type(2)));
extern "C" __global__ void k(const h2* a, const h2* b, float* o){
  int i=threadIdx.x; o[i]=__builtin_amdgcn_fdot2(a[i],b[i],o[i],false);
}
