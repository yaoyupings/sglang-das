#include <hip/hip_runtime.h>
#include <cstdio>
int main(){int v;hipDeviceGetAttribute(&v,hipDeviceAttributeMaxSharedMemoryPerBlock,0);printf("smem/block %d\n",v);
hipDeviceGetAttribute(&v,hipDeviceAttributeMaxSharedMemoryPerMultiprocessor,0);printf("smem/CU %d\n",v);}
