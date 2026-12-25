#include <hip/hip_runtime.h>
#include <type_traits>

__device__ __forceinline__ float low_float(unsigned packed) {
    return __uint_as_float(packed << 16);
}

__device__ __forceinline__ float high_float(unsigned packed) {
    return __uint_as_float(packed & 0xffff0000u);
}

__device__ __forceinline__ unsigned pair_bf16(float first, float second) {
    unsigned packed;
    asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(packed) : "v"(first), "v"(second));
    return packed;
}

__device__ __forceinline__ float activate(float value) {
    return value * __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(-value * 1.4426950408889634f));
}

template<int Threads>
__global__ __launch_bounds__(Threads) void silu256(const uint4* __restrict__ source,
        uint2* __restrict__ output, float* __restrict__ scales, int rows) {
    const int index = blockIdx.x * Threads + threadIdx.x;
    const int row = index / 32;
    const int lane = index % 32;
    if (row >= rows) return;
    const uint4 gate = source[row * 64 + lane];
    const uint4 up = source[row * 64 + lane + 32];
    float values[8];
    float maximum = 1.e-10f;
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const unsigned inputs = reinterpret_cast<const unsigned*>(&gate)[pair];
        const unsigned weights = reinterpret_cast<const unsigned*>(&up)[pair];
        const unsigned active = pair_bf16(activate(low_float(inputs)), activate(high_float(inputs)));
        const unsigned result = pair_bf16(low_float(active) * low_float(weights),
                                          high_float(active) * high_float(weights));
        values[2 * pair] = low_float(result);
        values[2 * pair + 1] = high_float(result);
        maximum = fmaxf(maximum, fmaxf(fabsf(low_float(result)), fabsf(high_float(result))));
    }
#ifdef WELM_SILU_SWIZZLE
    const auto exchange = [](float value, auto mask) {
        return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(value), 31 | (decltype(mask)::value << 10)));
    };
    maximum = fmaxf(maximum, exchange(maximum, std::integral_constant<int, 16>{}));
    maximum = fmaxf(maximum, exchange(maximum, std::integral_constant<int, 8>{}));
    maximum = fmaxf(maximum, exchange(maximum, std::integral_constant<int, 4>{}));
    maximum = fmaxf(maximum, exchange(maximum, std::integral_constant<int, 2>{}));
    maximum = fmaxf(maximum, exchange(maximum, std::integral_constant<int, 1>{}));
#else
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        maximum = fmaxf(maximum, __shfl_xor(maximum, offset, 32));
#endif
    if (lane == 0) scales[row] = maximum / 448.f;
    const float inverse = 448.f / maximum;
    unsigned packed[2];
#pragma unroll
    for (int group = 0; group < 2; ++group) {
        const float* part = values + group * 4;
        unsigned half = __builtin_hcu_cvt_pk_fp8_f32(part[0] * inverse, part[1] * inverse, 0, false);
        packed[group] = __builtin_hcu_cvt_pk_fp8_f32(part[2] * inverse, part[3] * inverse, half, true);
    }
    output[index] = make_uint2(packed[0], packed[1]);
}

extern "C" int launch_silu256(const uint4* source, uint2* output, float* scales,
                               int rows, int threads, hipStream_t stream) {
    if (threads == 64)
        silu256<64><<<(rows + 1) / 2, 64, 0, stream>>>(source, output, scales, rows);
    else if (threads == 128)
        silu256<128><<<(rows + 3) / 4, 128, 0, stream>>>(source, output, scales, rows);
    else
        silu256<256><<<(rows + 7) / 8, 256, 0, stream>>>(source, output, scales, rows);
    return hipGetLastError();
}
