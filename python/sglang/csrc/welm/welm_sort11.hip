#include <hip/hip_runtime.h>
#include <stdint.h>

#ifdef WELM_ROUTE_TRACE
constexpr int capacity = 8192;
__device__ unsigned route_counter;
__device__ uint16_t samples[capacity][353];

extern "C" int dump_routes(uint16_t* output, unsigned* total) {
    auto status = hipMemcpyFromSymbol(total, HIP_SYMBOL(route_counter), sizeof(unsigned));
    if (status != hipSuccess) return status;
    return hipMemcpyFromSymbol(output, HIP_SYMBOL(samples), sizeof(samples));
}
#endif

template <typename Index>
__global__ __launch_bounds__(512) void sort11(const Index* routes, int rows, int* tokens,
                                             int* experts, int* valid) {
    __shared__ unsigned masks[513];
    __shared__ int starts[513];
    __shared__ int totals[8];
    const int lane = threadIdx.x;
    const int wave = lane / 64;
    const int token = lane / 11;
    const unsigned bit = 1u << (token & 31);
    const unsigned expert = token < rows ? unsigned(routes[lane]) : 513;
#ifdef WELM_ROUTE_TRACE
    __shared__ unsigned position;
    if (lane == 0) position = atomicAdd(&route_counter, 1u);
#endif
    masks[lane] = 0;
    if (lane == 0) masks[512] = 0;
    __syncthreads();
#ifdef WELM_ROUTE_TRACE
    if (position % 13 == 0) {
        const unsigned sample = position / 13 % capacity;
        if (lane == 0) samples[sample][0] = rows;
        if (lane < 352) samples[sample][lane + 1] = expert;
    }
#endif
    if (expert <= 512) atomicOr(masks + expert, bit);
    __syncthreads();
    const int count = __popc(masks[lane]);
    const auto active = __ballot(count > 0);
    const auto second = __ballot(count > 16);
    const auto lower = (1ull << (lane & 63)) - 1;
    if ((lane & 63) == 0) totals[wave] = __popcll(active) + __popcll(second);
    __syncthreads();
    int before = 0;
    int total = 0;
    #pragma unroll
    for (int group = 0; group < 8; ++group) {
        before += group < wave ? totals[group] : 0;
        total += totals[group];
    }
    starts[lane] = before + __popcll(active & lower) + __popcll(second & lower);
    if (lane == 0) {
        starts[512] = total;
        *valid = (total + (__popc(masks[512]) + 15) / 16) * 16;
    }
    __syncthreads();
    if (expert > 512) return;
    const unsigned mask = masks[expert];
    const int offset = __popc(mask & (bit - 1));
    const int block = starts[expert] + offset / 16;
    tokens[block * 16 + offset % 16] = token | ((lane % 11) << 24);
    if (offset % 16 == 0) {
        experts[block] = expert;
        const int used = __popc(mask) - offset;
        #pragma unroll
        for (int column = 1; column < 16; ++column) {
            if (column >= used) tokens[block * 16 + column] = rows | (11 << 24);
        }
    }
}

extern "C" int launch_sort11(const void* routes, int wide, int rows, int* tokens, int* experts,
                             int* valid, hipStream_t stream) {
    if (rows < 1 || rows > 32) return -1;
    if (wide) sort11<<<1, 512, 0, stream>>>(static_cast<const int64_t*>(routes), rows, tokens, experts, valid);
    else sort11<<<1, 512, 0, stream>>>(static_cast<const int*>(routes), rows, tokens, experts, valid);
    return hipGetLastError();
}
