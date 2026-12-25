#include <hip/hip_runtime.h>
#include <stdint.h>

using Bytes = char __attribute__((ext_vector_type(8)));
using Accum = float __attribute__((ext_vector_type(4)));
struct alignas(16) Pair { Bytes first, second; };

template<int Groups, int Waves, int Depth>
__global__ __launch_bounds__(64 * Waves) void project_fp8(
    const Pair* __restrict__ inputs, const Pair* __restrict__ weights,
    const float* __restrict__ scales, const float* __restrict__ factors,
    uint16_t* __restrict__ output, int rows, int width) {
    int lane = threadIdx.x % 64, wave = threadIdx.x / 64;
    int sub = lane / 16, column = blockIdx.x * 16 + lane % 16;
    int first = blockIdx.y * (Groups * 16) + lane % 16;
#ifdef WELM_PREPACK
    int offset = blockIdx.x * Depth + lane;
#else
    int offset = min(column, width - 1) * (Depth / 16) + sub;
#endif
    Accum sums[Groups] = {};
    #pragma unroll
    for (int step = 0; step < Depth / 64; step += Waves) {
        int inner = (step + wave) * 4;
#ifdef WELM_PREPACK
        Pair right = weights[offset + (step + wave) * 64];
#else
        Pair right = weights[offset + inner];
#endif
        #pragma unroll
        for (int group = 0; group < Groups; ++group) {
            int token = min(first + 16 * group, rows - 1);
            Pair left = inputs[token * (Depth / 16) + sub + inner];
            sums[group] = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(left.first, right.first, sums[group], 1, 0);
            sums[group] = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(left.second, right.second, sums[group], 1, 0);
        }
    }
    __shared__ Accum partial[Waves][Groups][64];
    if constexpr (Waves > 1) {
        if (wave) {
            #pragma unroll
            for (int group = 0; group < Groups; ++group) partial[wave][group][lane] = sums[group];
        }
        __syncthreads();
        if (wave) return;
        #pragma unroll
        for (int other = 1; other < Waves; ++other) {
            #pragma unroll
            for (int group = 0; group < Groups; ++group) sums[group] += partial[other][group][lane];
        }
    }
    #pragma unroll
    for (int group = 0; group < Groups; ++group) {
        int token = first + 16 * group;
        if (token >= rows) continue;
        ushort4 result;
        #pragma unroll
        for (int item = 0; item < 4; ++item) {
            int channel = blockIdx.x * 16 + 4 * sub + item;
            if (channel >= width) return;
            float value = sums[group][item] * factors[channel] * scales[token];
            uint32_t bits = __float_as_uint(value);
            reinterpret_cast<uint16_t*>(&result)[item] = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
        }
        *reinterpret_cast<ushort4*>(output + token * width + blockIdx.x * 16 + 4 * sub) = result;
    }
    return;
}

template<int Groups, int Waves, int Depth>
void launch(const Pair* inputs, const Pair* weights, const float* scales, const float* factors,
            uint16_t* output, int rows, int width, hipStream_t stream) {
    dim3 grid((width + 15) / 16, (rows + Groups * 16 - 1) / (Groups * 16));
    project_fp8<Groups, Waves, Depth><<<grid, 64 * Waves, 0, stream>>>(inputs, weights, scales, factors, output, rows, width);
    return;
}

extern "C" int skinny(const Pair* inputs, const Pair* weights, const float* scales, const float* factors,
                      uint16_t* output, int rows, int width, int depth, int groups, int waves, hipStream_t stream) {
    if ((depth != 2048 && depth != 3072) || rows < 1 || rows > 128 || width < 1 || width % 4) return -1;
    #define SELECT(GROUPS, WAVES) if (groups == GROUPS && waves == WAVES) { \
        auto kernel = depth == 3072 ? launch<GROUPS, WAVES, 3072> : launch<GROUPS, WAVES, 2048>; \
        kernel(inputs, weights, scales, factors, output, rows, width, stream); return 0; }
    SELECT(1, 1) SELECT(1, 2) SELECT(1, 4) SELECT(1, 8)
    SELECT(2, 1) SELECT(2, 2) SELECT(2, 4) SELECT(2, 8)
    #undef SELECT
    return -2;
}

extern "C" int skinny_layout() {
#ifdef WELM_PREPACK
    return 1;
#else
    return 0;
#endif
}
