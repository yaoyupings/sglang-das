#include <hip/hip_runtime.h>
#include <stdio.h>
typedef float f4 __attribute__((ext_vector_type(4)));
typedef unsigned short u4 __attribute__((__vector_size__(4 * sizeof(unsigned short))));
__global__ void k(float* o, int n) {
  f4 acc[8]; for (int j=0;j<8;j++) acc[j]=f4{0,0,0,0};
  u4 a={(unsigned short)threadIdx.x,1,2,3}, b={3,2,1,(unsigned short)threadIdx.x};
  for (int i=0;i<n;i++)
#pragma unroll
    for (int j=0;j<8;j++) acc[j]=__builtin_hcu_mmac_f32_16x16x16_bf16(a,b,acc[j]);
  float s=0; for(int j=0;j<8;j++) s+=acc[j][0]+acc[j][1]+acc[j][2]+acc[j][3];
  o[blockIdx.x*blockDim.x+threadIdx.x]=s;
}
int main(){
  hipDeviceProp_t p; hipGetDeviceProperties(&p,0);
  printf("CUs %d clock %d kHz lds/block %zu lds/CU %zu regs/block %d\n",p.multiProcessorCount,p.clockRate,p.sharedMemPerBlock,p.maxSharedMemoryPerMultiProcessor,p.regsPerBlock);
  float* o; hipMalloc(&o, 1<<26);
  for (int wpb : {1,2,4,8}) for (int bpc : {1,2,4}) {
    int blocks=p.multiProcessorCount*bpc, n=4096;
    hipLaunchKernelGGL(k,dim3(blocks),dim3(64*wpb),0,0,o,n); hipDeviceSynchronize();
    hipEvent_t a,b; hipEventCreate(&a); hipEventCreate(&b); hipEventRecord(a);
    hipLaunchKernelGGL(k,dim3(blocks),dim3(64*wpb),0,0,o,n); hipEventRecord(b); hipEventSynchronize(b);
    float ms; hipEventElapsedTime(&ms,a,b);
    double fl=2.0*16*16*16*8*(double)n*blocks*wpb;
    printf("waves/block %d blocks/CU %d : %.1f TF\n",wpb,bpc,fl/ms/1e9);
  }
}
