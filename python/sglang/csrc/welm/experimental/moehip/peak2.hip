#include <hip/hip_runtime.h>
#include <stdio.h>
typedef float f4 __attribute__((ext_vector_type(4)));
typedef unsigned short u4 __attribute__((__vector_size__(4 * sizeof(unsigned short))));
template<int LDS, int NACC>
__global__ __launch_bounds__(256) void k(float* o, int n) {
  __shared__ float sm[LDS/4];
  f4 acc[NACC]; for (int j=0;j<NACC;j++) acc[j]=f4{0,0,0,0};
  u4 a={(unsigned short)threadIdx.x,1,2,3}, b={3,2,1,(unsigned short)threadIdx.x};
  sm[threadIdx.x]=threadIdx.x; __syncthreads();
  for (int i=0;i<n;i++)
#pragma unroll
    for (int j=0;j<NACC;j++) acc[j]=__builtin_hcu_mmac_f32_16x16x16_bf16(a,b,acc[j]);
  float s=sm[(threadIdx.x+1)&255]; for(int j=0;j<NACC;j++) s+=acc[j][0]+acc[j][1]+acc[j][2]+acc[j][3];
  o[blockIdx.x*blockDim.x+threadIdx.x]=s;
}
template<int LDS,int NACC> void run(const char* nm){
  float* o; hipMalloc(&o, 1<<26);
  for (int bpc : {1,2,3,4}) {
    int blocks=64*bpc, n=2048;
    hipLaunchKernelGGL((k<LDS,NACC>),dim3(blocks),dim3(256),0,0,o,n); hipDeviceSynchronize();
    hipEvent_t a,b; hipEventCreate(&a); hipEventCreate(&b); hipEventRecord(a);
    hipLaunchKernelGGL((k<LDS,NACC>),dim3(blocks),dim3(256),0,0,o,n); hipEventRecord(b); hipEventSynchronize(b);
    float ms; hipEventElapsedTime(&ms,a,b);
    printf("%s blocks/CU %d : %.3f ms %.1f TF\n",nm,bpc,ms,2.0*4096*NACC*(double)n*blocks*4/ms/1e9);
  }
  hipFree(o);
}
int main(){ run<1024,16>("lds1k acc16"); run<32768,16>("lds32k acc16"); run<20480,16>("lds20k acc16"); run<32768,40>("lds32k acc40");}
