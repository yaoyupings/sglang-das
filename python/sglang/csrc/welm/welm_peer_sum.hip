#include <hip/hip_runtime.h>

__device__ __forceinline__ float lower(unsigned word) {
    return __uint_as_float(word << 16);
}

__device__ __forceinline__ float upper(unsigned word) {
    return __uint_as_float(word & 0xffff0000u);
}

__device__ __forceinline__ unsigned rounded(float first, float second) {
    unsigned packed;
    asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(packed) : "v"(first), "v"(second));
    return packed;
}

template<int Threads>
__global__ __launch_bounds__(Threads) void sum_send(const uint4* __restrict__ source,
        uint4* __restrict__ output, uint4* __restrict__ peer, float scale) {
    const int index = blockIdx.x * Threads + threadIdx.x;
    const int row = index / 256;
    const int column = index % 256;
    float sums[8] = {};
#pragma unroll
    for (int expert = 0; expert < 11; ++expert) {
        const uint4 item = source[(row * 11 + expert) * 256 + column];
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const unsigned word = reinterpret_cast<const unsigned*>(&item)[pair];
            sums[2 * pair] += lower(word);
            sums[2 * pair + 1] += upper(word);
        }
    }
    uint4 result;
#pragma unroll
    for (int pair = 0; pair < 4; ++pair)
        reinterpret_cast<unsigned*>(&result)[pair] = rounded(sums[2 * pair] * scale, sums[2 * pair + 1] * scale);
    peer[index] = result;
    output[index] = result;
}

__global__ void combine(uint4* __restrict__ output, const uint4* __restrict__ incoming) {
    const int index = blockIdx.x * 256 + threadIdx.x;
    const uint4 local = output[index];
    const uint4 other = incoming[index];
    uint4 result;
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const unsigned left = reinterpret_cast<const unsigned*>(&local)[pair];
        const unsigned right = reinterpret_cast<const unsigned*>(&other)[pair];
        reinterpret_cast<unsigned*>(&result)[pair] = rounded(lower(left) + lower(right), upper(left) + upper(right));
    }
    output[index] = result;
}

extern "C" int peer_sum(const uint4* source, uint4* output, uint4* peer, int rows,
                        float scale, int threads, hipStream_t stream) {
    if (threads == 64) sum_send<64><<<rows * 4, 64, 0, stream>>>(source, output, peer, scale);
    else if (threads == 128) sum_send<128><<<rows * 2, 128, 0, stream>>>(source, output, peer, scale);
    else sum_send<256><<<rows, 256, 0, stream>>>(source, output, peer, scale);
    return hipGetLastError();
}

extern "C" int peer_combine(uint4* output, const uint4* incoming, int rows, hipStream_t stream) {
    combine<<<rows, 256, 0, stream>>>(output, incoming);
    return hipGetLastError();
}
