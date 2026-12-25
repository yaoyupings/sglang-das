#include <hip/hip_runtime.h>
#include <stdio.h>
#include <vector>
#include <algorithm>
#include <random>
typedef unsigned short u8 __attribute__((__vector_size__(8 * sizeof(unsigned short))));
// rows of H=2048 bf16 (4KB). Each wave: 16 rows (perm) x SEG bytes per lane-group.
// MODE 0: lane (c,g): row c, 16B at g*16 + q*64  (64B per row per instr)  [current down epilogue]
// MODE 1: lane l: row l/8, 16B at (l%8)*16 (8 rows x 128B per instr)
// MODE 2: contiguous: whole wave writes 1KB contiguous
template<int MODE, int LDSB=4>
__global__ __launch_bounds__(256) void k(unsigned short* C, const int* perm, int nrows) {
  __shared__ int sm[LDSB/4]; sm[threadIdx.x % (LDSB/4)] = 0; __syncthreads();
  if (sm[(threadIdx.x+1) % (LDSB/4)] == 12345) return;
  int wave = blockIdx.x * 4 + (threadIdx.x >> 6), lane = threadIdx.x & 63;
  u8 v; for (int j=0;j<8;j++) v[j]=lane+j;
  if (MODE == 0) {
    int rb = wave * 16; if (rb >= nrows) return;
    int c = lane & 15, g = lane >> 4;
    unsigned short* row = C + (size_t)perm[rb + c] * 2048;
    for (int h = 0; h < 2048; h += 64) {
      *reinterpret_cast<u8*>(row + h + 8*g) = v;
      *reinterpret_cast<u8*>(row + h + 32 + 8*g) = v;
    }
  } else if (MODE == 1) {
    int rb = wave * 16; if (rb >= nrows) return;
    for (int half = 0; half < 2; half++) {
      unsigned short* row = C + (size_t)perm[rb + half*8 + (lane >> 3)] * 2048;
      for (int h = 0; h < 2048; h += 64) *reinterpret_cast<u8*>(row + h + 8 * (lane & 7)) = v;
    }
  } else {
    int rb = wave * 16; if (rb >= nrows) return;
    unsigned short* base = C + (size_t)rb * 2048;
    for (int o = 0; o < 16 * 2048; o += 512) *reinterpret_cast<u8*>(base + o + 8 * lane) = v;
  }
}
int main(){
  int nrows = 24576*11; size_t bytes=(size_t)nrows*4096;
  unsigned short* C; hipMalloc(&C, bytes); int* P; hipMalloc(&P, nrows*4);
  std::vector<int> p(nrows); for(int i=0;i<nrows;i++) p[i]=i; std::shuffle(p.begin(),p.end(),std::mt19937(1));
  hipMemcpy(P,p.data(),nrows*4,hipMemcpyHostToDevice);
  int blocks = (nrows/16 + 3)/4;
  auto run=[&](auto kern,const char* nm){ hipLaunchKernelGGL(kern,dim3(blocks),dim3(256),0,0,C,P,nrows); hipDeviceSynchronize();
    hipEvent_t a,b; hipEventCreate(&a); hipEventCreate(&b); hipEventRecord(a);
    for(int i=0;i<5;i++) hipLaunchKernelGGL(kern,dim3(blocks),dim3(256),0,0,C,P,nrows);
    hipEventRecord(b); hipEventSynchronize(b); float ms; hipEventElapsedTime(&ms,a,b); ms/=5;
    printf("%s %.3f ms %.0f GB/s\n",nm,ms,bytes/ms/1e6);};
  run(k<0>,"mode0 rand rows 64B/row/instr"); run(k<1>,"mode1 rand rows 128B/row/instr"); run(k<2>,"mode2 contiguous");
  hipMemcpy(P,p.data(),0,hipMemcpyHostToDevice);
  for(int i=0;i<nrows;i++) p[i]=i; hipMemcpy(P,p.data(),nrows*4,hipMemcpyHostToDevice);
  run(k<0>,"mode0 seq rows"); run(k<1>,"mode1 seq rows");
  for(int i=0;i<nrows;i++) p[i]=i; std::shuffle(p.begin(),p.end(),std::mt19937(1)); hipMemcpy(P,p.data(),nrows*4,hipMemcpyHostToDevice);
  run(k<0,65536>,"mode0 rand 64KB LDS (1 blk/CU)"); run(k<0,32768>,"mode0 rand 32KB LDS"); run(k<0,16384>,"mode0 rand 16KB LDS");
}
