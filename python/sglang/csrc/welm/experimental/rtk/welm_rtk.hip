// WeLM router top-k (decode): replaces welmv4_fast_op._welm_router_topk_kernel (WRITE_SCORES=0, SHARED_ID=-1).
// One 64-lane wave per row. logits = sum_s part[s][row] (fixed order, as Triton), scores = sigmoid,
// routing = scores + bias, same int64 key / tie_rank ordering, TOPK rounds of wave-wide max.
#include <hip/hip_runtime.h>
#include <stdint.h>

template <int N, int TOPK, int SPLIT_K>
__global__ void __launch_bounds__(64) rtk_kernel(const float* __restrict__ part, const float* __restrict__ bias,
                                                 float* __restrict__ tw, int64_t* __restrict__ tid, int M) {
    constexpr int E = N / 64;
    const int row = blockIdx.x, l = threadIdx.x;
    float lg[E];
#pragma unroll
    for (int i = 0; i < E; i++) lg[i] = 0.f;
#pragma unroll
    for (int s = 0; s < SPLIT_K; s++) {
        const float* p = part + ((long)s * M + row) * N;
#pragma unroll
        for (int i = 0; i < E; i++) lg[i] += p[l + 64 * i];
    }
    int64_t key[E];
#pragma unroll
    for (int i = 0; i < E; i++) {
        const int o = l + 64 * i;
        float sc = 1.0f / (1.0f + expf(-lg[i]));
        if (!(sc == sc)) sc = -INFINITY;
        float r = sc + bias[o];
        r = r + 0.0f;
        int32_t b = __float_as_int(r);
        int64_t ord = (int64_t)(b >= 0 ? b : (b ^ 0x7FFFFFFF));
        const int lane_idx = (o % 128) / 4, local_idx = (o / 128) * 4 + (o % 4);
        const int tie = lane_idx * (N / 32) + local_idx;
        key[i] = (ord << 32) | (int64_t)((N - 1 - tie) * N + o);
    }
    const int64_t NEG = INT64_MIN;
    int myid = 0;
#pragma unroll
    for (int k = 0; k < TOPK; k++) {
        int64_t m = key[0];
#pragma unroll
        for (int i = 1; i < E; i++) m = key[i] > m ? key[i] : m;
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) {
            int64_t t = __shfl_xor(m, o, 64);
            m = t > m ? t : m;
        }
        const int idx = (int)(m & (N - 1));
        if (l == k) myid = idx;
#pragma unroll
        for (int i = 0; i < E; i++)
            if (l + 64 * i == idx) key[i] = NEG;
    }
    if (l < TOPK) {
        float g = 0.f;
#pragma unroll
        for (int s = 0; s < SPLIT_K; s++) g += part[((long)s * M + row) * N + myid];
        float w = 1.0f / (1.0f + expf(-g));
        if (!(w == w)) w = -INFINITY;
        tw[row * TOPK + l] = w;
        tid[row * TOPK + l] = myid;
    }
}

extern "C" int welm_rtk_launch(const void* part, const void* bias, void* tw, void* tid, int M, int N, int topk,
                               int split_k, hipStream_t st) {
    if (N != 512 || topk != 10) return -1;
#define L(S) hipLaunchKernelGGL((rtk_kernel<512, 10, S>), dim3(M), dim3(64), 0, st, (const float*)part, \
                                (const float*)bias, (float*)tw, (int64_t*)tid, M)
    switch (split_k) {
        case 1: L(1); break;
        case 2: L(2); break;
        case 4: L(4); break;
        case 8: L(8); break;
        case 16: L(16); break;
        default: return -2;
    }
#undef L
    return (int)hipGetLastError();
}
