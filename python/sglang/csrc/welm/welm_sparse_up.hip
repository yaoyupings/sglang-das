#include <hip/hip_runtime.h>
#include <stdint.h>

using Bytes = char __attribute__((ext_vector_type(8)));
using Accum = float __attribute__((ext_vector_type(4)));

template<int Width, bool Direct, int Waves = 1>
__global__ __launch_bounds__(Waves * 64) void sparse_down(
    const char* __restrict__ inputs, const char* __restrict__ weights,
    uint16_t* __restrict__ output, const float* __restrict__ scales,
    const float* __restrict__ channels, const float* __restrict__ scores,
    const unsigned* __restrict__ tokens, const int* __restrict__ experts,
    const int* __restrict__ count, int rows) {
    const int block = blockIdx.y;
    if (block * 16 >= *count) return;
    const int expert = experts[block];
    const int lane = threadIdx.x % 64;
    const int wave = threadIdx.x / 64;
    const int row = lane % 16;
    const int group = lane / 16;
    const unsigned route = tokens[block * 16 + row];
    const int index = (route & 0xffffff) * 11 + (route >> 24);
    const bool active = (route >> 24) < 11 && index < rows * 11;
    const int column = (blockIdx.x * Waves + wave) * Width;
#ifdef WELM_TILE_WEIGHTS
    const char* matrix = weights + expert * 524288 + column * 256 + lane * 16;
    constexpr int weight_stride = Width * 64;
#else
    const char* matrix = weights + expert * 524288 + column * 64 + lane * 16;
    constexpr int weight_stride = 131072;
#endif
    constexpr int tiles = Width / 16;
    uint4 activation[4] = {};
    uint4 weight[tiles][4];
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        #pragma unroll
        for (int tile = 0; tile < tiles; ++tile)
            weight[tile][step] = *reinterpret_cast<const uint4*>(matrix + step * weight_stride + tile * 1024);
        if (active) activation[step] = *reinterpret_cast<const uint4*>(inputs + index * 256 + group * 16 + step * 64);
    }
    const float scale = active ? scales[index] * scores[index] : 0.f;
    __shared__ uint16_t packed[Waves][16][Width];
    #pragma unroll
    for (int tile = 0; tile < tiles; ++tile) {
        Accum sum = {};
        #pragma unroll
        for (int fragment = 0; fragment < 8; ++fragment)
            sum = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(
                reinterpret_cast<Bytes*>(activation)[fragment],
                reinterpret_cast<Bytes*>(weight[tile])[fragment], sum, 0, 0);
        if (active) {
            #pragma unroll
            for (int element = 0; element < 4; ++element) {
                const int offset = tile * 16 + element * 4 + group;
                const float value = sum[element] * scale * channels[expert * 2048 + column + offset];
                uint16_t rounded;
                asm("v_cvt_bf16_f32 %0, %1" : "=v"(rounded) : "v"(value));
                if constexpr (Direct) output[index * 2048 + column + offset] = rounded;
                else packed[wave][row][offset] = rounded;
            }
        }
    }
    if constexpr (!Direct) {
        __syncthreads();
        for (int slot = lane; slot < 16 * Width / 8; slot += 64) {
            const int write_row = slot / (Width / 8);
            const int offset = slot % (Width / 8) * 8;
            const unsigned target = tokens[block * 16 + write_row];
            const int destination = (target & 0xffffff) * 11 + (target >> 24);
            if ((target >> 24) < 11 && destination < rows * 11)
                *reinterpret_cast<uint4*>(output + destination * 2048 + column + offset) =
                    *reinterpret_cast<uint4*>(&packed[wave][write_row][offset]);
        }
    }
}

extern "C" int launch_down(const char* inputs, const char* weights, uint16_t* output,
    const float* scales, const float* channels, const float* scores, const unsigned* tokens,
    const int* experts, const int* count, int rows, int variant, hipStream_t stream) {
    if (rows < 1 || rows > 32) return -1;
    const auto launch = [&](auto kernel, int width, int waves = 1) {
        kernel<<<dim3(2048 / (width * waves), rows * 11), 64 * waves, 0, stream>>>(
            inputs, weights, output, scales, channels, scores, tokens, experts, count, rows);
    };
    switch (variant) {
        case 0: launch(sparse_down<32, false>, 32); break;
        case 1: launch(sparse_down<32, true>, 32); break;
        case 2: launch(sparse_down<64, false>, 64); break;
        case 3: launch(sparse_down<64, true>, 64); break;
        case 4: launch(sparse_down<32, false, 4>, 32, 4); break;
        case 5: launch(sparse_down<32, true, 4>, 32, 4); break;
        case 6: launch(sparse_down<32, false, 8>, 32, 8); break;
        case 7: launch(sparse_down<32, true, 8>, 32, 8); break;
        case 8: launch(sparse_down<64, false, 4>, 64, 4); break;
        case 9: launch(sparse_down<64, true, 4>, 64, 4); break;
        default: return -1;
    }
    return hipGetLastError();
}

template<int Width, bool Sparse, bool Direct, bool Single = false, int Groups = 1>
__global__ __launch_bounds__(128 * Groups) void sparse_up(
    const char* __restrict__ inputs, const char* __restrict__ weights,
    uint16_t* __restrict__ output, const float* __restrict__ scales,
    const float* __restrict__ channels, const unsigned* __restrict__ tokens,
    const int* __restrict__ experts, const int* __restrict__ count, int rows) {
    constexpr int tiles = Width / 16;
    const int block = blockIdx.y;
    if (block * 16 >= *count) return;
    const int expert = experts[block];
    constexpr int threads = Single ? 64 : 128;
    const int subgroup = threadIdx.x / threads;
    const int local = threadIdx.x % threads;
    const int wave = local / 64;
    const int lane = threadIdx.x % 64;
    const int row = lane % 16;
    const int group = lane / 16;
    const unsigned route = tokens[block * 16 + row];
    const int token = route & 0xffffff;
    const int choice = route >> 24;
    const bool active = choice < 11 && token < rows;
    const int column = (blockIdx.x * Groups + subgroup) * Width;
    const char* source = inputs + (active ? token : 0) * 2048 + wave * 128 + group * 16;
#ifdef WELM_TILE_WEIGHTS
    constexpr int weight_stride = Width * 64;
    const char* matrix = weights + expert * 1048576 + column * 2048 + wave * 2 * weight_stride + lane * 16;
#else
    constexpr int weight_stride = 32768;
    const char* matrix = weights + expert * 1048576 + column * 64 + wave * 65536 + lane * 16;
#endif
    Accum sums[tiles] = {};
    Accum other[tiles] = {};
    #pragma unroll 2
    for (int step = 0; step < (Single ? 16 : 8); ++step) {
        uint4 activation[2] = {};
        uint4 weight[tiles][2];
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            if (!Sparse || active)
                activation[half] = *reinterpret_cast<const uint4*>(source + step * (Single ? 128 : 256) + half * 64);
            #pragma unroll
            for (int tile = 0; tile < tiles; ++tile)
                weight[tile][half] = *reinterpret_cast<const uint4*>(matrix + (step * (Single ? 2 : 4) + half) * weight_stride + tile * 1024);
        }
        #pragma unroll
        for (int tile = 0; tile < tiles; ++tile) {
            auto& accumulator = Single && (step & 1) ? other[tile] : sums[tile];
            #pragma unroll
            for (int fragment = 0; fragment < 4; ++fragment)
                accumulator = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(
                    reinterpret_cast<Bytes*>(activation)[fragment],
                    reinterpret_cast<Bytes*>(weight[tile])[fragment], accumulator, 0, 0);
        }
    }
    __shared__ Accum partial[Groups][tiles][64];
    __shared__ uint16_t packed[Groups][16][Width];
    if constexpr (!Single) {
        if (wave == 1) {
            #pragma unroll
            for (int tile = 0; tile < tiles; ++tile) partial[subgroup][tile][lane] = sums[tile];
        }
        __syncthreads();
    }
    if (wave == 0 && active) {
        const float scale = scales[token];
        #pragma unroll
        for (int tile = 0; tile < tiles; ++tile) {
            const Accum result = sums[tile] + (Single ? other[tile] : partial[subgroup][tile][lane]);
            #pragma unroll
            for (int element = 0; element < 4; ++element) {
                const int offset = tile * 16 + element * 4 + group;
                const float value = result[element] * scale * channels[expert * 512 + column + offset];
                uint16_t rounded;
                asm("v_cvt_bf16_f32 %0, %1" : "=v"(rounded) : "v"(value));
                if constexpr (Direct) output[(token * 11 + choice) * 512 + column + offset] = rounded;
                else packed[subgroup][row][offset] = rounded;
            }
        }
    }
    if constexpr (!Direct) {
        __syncthreads();
        const int write_row = local / (Width / 8);
        const int offset = local % (Width / 8) * 8;
        if (write_row < 16) {
            const unsigned target = tokens[block * 16 + write_row];
            const int index = target & 0xffffff;
            const int rank = target >> 24;
            if (index < rows && rank < 11)
                *reinterpret_cast<uint4*>(output + (index * 11 + rank) * 512 + column + offset) =
                    *reinterpret_cast<uint4*>(&packed[subgroup][write_row][offset]);
        }
    }
}

extern "C" int launch_up(const char* inputs, const char* weights, uint16_t* output,
    const float* scales, const float* channels, const unsigned* tokens, const int* experts,
    const int* count, int rows, int variant, hipStream_t stream) {
    if (rows < 1 || rows > 32) return -1;
    const auto launch = [&](auto kernel, int width, int threads = 128) {
        kernel<<<dim3(512 / width, rows * 11), threads, 0, stream>>>(
            inputs, weights, output, scales, channels, tokens, experts, count, rows);
    };
    switch (variant) {
        case 0: launch(sparse_up<64, false, false>, 64); break;
        case 1: launch(sparse_up<64, true, false>, 64); break;
        case 2: launch(sparse_up<64, true, true>, 64); break;
        case 3: launch(sparse_up<32, true, false>, 32); break;
        case 4: launch(sparse_up<32, true, false, true>, 32, 64); break;
        case 5: launch(sparse_up<32, true, true, true>, 32, 64); break;
        case 6: launch(sparse_up<16, true, false, true>, 16, 64); break;
        case 7: launch(sparse_up<16, true, true, true>, 16, 64); break;
        case 8: launch(sparse_up<32, true, false, false, 2>, 64, 256); break;
        case 9: launch(sparse_up<32, true, false, false, 4>, 128, 512); break;
        case 10: launch(sparse_up<32, true, false, true, 4>, 128, 256); break;
        case 11: launch(sparse_up<16, true, true, true, 4>, 64, 256); break;
        default: return -1;
    }
    return hipGetLastError();
}

#ifdef WELM_TILE_WEIGHTS
extern "C" int tile_weights_enabled() { return 1; }
#endif
