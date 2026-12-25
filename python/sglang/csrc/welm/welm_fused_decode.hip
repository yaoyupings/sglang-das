#include <hip/hip_runtime.h>
#include <stdint.h>

using Fragment = char __attribute__((ext_vector_type(8)));
using Accumulator = float __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint16_t round_bf(float value) {
    uint16_t result;
    asm("v_cvt_bf16_f32 %0, %1" : "=v"(result) : "v"(value));
    return result;
}

__device__ __forceinline__ float expand_bf(uint16_t value) {
    return __uint_as_float(unsigned(value) << 16);
}

__device__ __forceinline__ Accumulator dot64(uint4 inputs, uint4 weights, Accumulator sum) {
    #pragma unroll
    for (int half = 0; half < 2; ++half)
        sum = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(
            reinterpret_cast<Fragment*>(&inputs)[half], reinterpret_cast<Fragment*>(&weights)[half], sum, 0, 0);
    return sum;
}

template<int Stripes>
__global__ __launch_bounds__(512 / Stripes) void up_silu_quant(
    const char* __restrict__ inputs, const char* __restrict__ weights, unsigned* __restrict__ output,
    const float* __restrict__ scales, const float* __restrict__ channels, float* __restrict__ out_scales,
    const unsigned* __restrict__ tokens, const int* __restrict__ experts, const int* __restrict__ count, int rows) {
    const int block = blockIdx.x;
    if (block * 16 >= *count) return;
    const int expert = experts[block];
    const int wave = threadIdx.x / 64;
    const int lane = threadIdx.x % 64;
    const int row = lane % 16;
    const int group = lane / 16;
    const unsigned route = tokens[block * 16 + row];
    const int token = route & 0xffffff;
    const int choice = route >> 24;
    const bool active = token < rows && choice < 11;
    constexpr int width = 256 / Stripes;
    const int base = blockIdx.y * width;
    const int column = base + wave * 32;
    const char* matrix = weights + expert * 1048576 + column * 64 + lane * 16;
    Accumulator sums[2][4] = {};
    #pragma unroll 1
    for (int step = 0; step < 8; ++step) {
        #pragma unroll
        for (int chain = 0; chain < 2; ++chain) {
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int depth = step * 4 + chain * 2 + half;
                uint4 activation = {};
                if (active) activation = *reinterpret_cast<const uint4*>(inputs + token * 2048 + depth * 64 + group * 16);
                #pragma unroll
                for (int tile = 0; tile < 4; ++tile) {
                    const int offset = depth * 32768 + tile % 2 * 1024 + tile / 2 * 16384;
                    const uint4 weight = *reinterpret_cast<const uint4*>(matrix + offset);
                    sums[chain][tile] = dot64(activation, weight, sums[chain][tile]);
                }
            }
        }
    }
    __shared__ uint16_t products[16][width];
    __shared__ float maxima[8][16];
    float maximum = 1.e-10f;
    if (active) {
        const float scale = scales[token];
        #pragma unroll
        for (int tile = 0; tile < 2; ++tile) {
            const Accumulator gate = sums[0][tile] + sums[1][tile];
            const Accumulator up = sums[0][tile + 2] + sums[1][tile + 2];
            #pragma unroll
            for (int element = 0; element < 4; ++element) {
                const int offset = column + tile * 16 + element * 4 + group;
                const float* factors = channels + expert * 512 + offset;
                const float logit = expand_bf(round_bf(gate[element] * scale * factors[0]));
                const float value = expand_bf(round_bf(up[element] * scale * factors[256]));
                const float activated = logit * __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(-logit * 1.4426950408889634f));
                const uint16_t product = round_bf(expand_bf(round_bf(activated)) * value);
                products[row][offset - base] = product;
                maximum = fmaxf(maximum, fabsf(expand_bf(product)));
            }
        }
    }
    if constexpr (Stripes > 1) {
        __syncthreads();
        const int write_row = threadIdx.x / (width / 8);
        const int offset = threadIdx.x % (width / 8) * 8;
        const unsigned target = tokens[block * 16 + write_row];
        if ((target >> 24) < 11 && (target & 0xffffff) < rows) {
            const int destination = (target & 0xffffff) * 11 + (target >> 24);
            reinterpret_cast<uint4*>(output)[destination * 32 + (base + offset) / 8] =
                *reinterpret_cast<uint4*>(&products[write_row][offset]);
        }
        return;
    }
    maximum = fmaxf(maximum, __shfl_xor(maximum, 16));
    maximum = fmaxf(maximum, __shfl_xor(maximum, 32));
    if (group == 0) maxima[wave][row] = maximum;
    __syncthreads();
    const int write_row = threadIdx.x / 32;
    const int part = threadIdx.x % 32;
    const unsigned target = tokens[block * 16 + write_row];
    if ((target >> 24) >= 11 || (target & 0xffffff) >= rows) return;
    const int index = (target & 0xffffff) * 11 + (target >> 24);
    float peak = maxima[0][write_row];
    #pragma unroll
    for (int source = 1; source < 8; ++source) peak = fmaxf(peak, maxima[source][write_row]);
    if (!part) out_scales[index] = peak / 448.f;
    const float inverse = 448.f / peak;
    #pragma unroll
    for (int pack = 0; pack < 2; ++pack) {
        const auto values = &products[write_row][part * 8 + pack * 4];
        const unsigned low = __builtin_hcu_cvt_pk_fp8_f32(expand_bf(values[0]) * inverse, expand_bf(values[1]) * inverse, 0, false);
        output[index * 64 + part * 2 + pack] = __builtin_hcu_cvt_pk_fp8_f32(
            expand_bf(values[2]) * inverse, expand_bf(values[3]) * inverse, low, true);
    }
}

__global__ __launch_bounds__(256) void quantize_products(const uint4* products, uint2* output, float* scales, int count) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count * 32) return;
    const uint4 chunk = products[index];
    const auto values = reinterpret_cast<const uint16_t*>(&chunk);
    float peak = 1.e-10f;
    #pragma unroll
    for (int part = 0; part < 8; ++part) peak = fmaxf(peak, fabsf(expand_bf(values[part])));
    #pragma unroll
    for (int offset = 16; offset; offset >>= 1) peak = fmaxf(peak, __shfl_xor(peak, offset, 32));
    if (index % 32 == 0) scales[index / 32] = peak / 448.f;
    const float inverse = 448.f / peak;
    uint2 result;
    #pragma unroll
    for (int pack = 0; pack < 2; ++pack) {
        const auto part = values + pack * 4;
        const unsigned low = __builtin_hcu_cvt_pk_fp8_f32(expand_bf(part[0]) * inverse, expand_bf(part[1]) * inverse, 0, false);
        reinterpret_cast<unsigned*>(&result)[pack] = __builtin_hcu_cvt_pk_fp8_f32(
            expand_bf(part[2]) * inverse, expand_bf(part[3]) * inverse, low, true);
    }
    output[index] = result;
}

template<int Width, bool Pipeline, bool Rotate>
__device__ __forceinline__ void split_tile(
    const char* inputs, const char* weights, uint16_t* products, const float* scales,
    const float* channels, const unsigned* tokens, const int* experts, int block, int rows) {
    const int expert = experts[block];
    const int column = (Rotate ? (blockIdx.x + block * 5) % (256 / Width) : blockIdx.x) * Width;
    const int wave = threadIdx.x / 64;
    const int lane = threadIdx.x % 64;
    const int group = lane / 16;
    const unsigned route = tokens[block * 16 + lane % 16];
    const int token = route & 0xffffff;
    const int choice = route >> 24;
    const bool active = token < rows && choice < 11;
    const auto source = inputs + (active ? token : 0) * 2048 + wave * 128 + group * 16;
    const auto matrix = weights + expert * 1048576 + column * 64 + wave * 65536 + lane * 16;
    constexpr int tiles = Width / 16;
    Accumulator sums[tiles * 2] = {};
    struct Stage {
        uint4 activation[2];
        uint4 weight[tiles * 2][2];
    };
    const auto fetch = [&](int step) {
        Stage stage;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            stage.activation[half] = *reinterpret_cast<const uint4*>(source + step * 256 + half * 64);
            #pragma unroll
            for (int tile = 0; tile < tiles * 2; ++tile) {
                const int offset = (step * 4 + half) * 32768 + tile % tiles * 1024 + tile / tiles * 16384;
                stage.weight[tile][half] = *reinterpret_cast<const uint4*>(matrix + offset);
            }
        }
        return stage;
    };
    const auto consume = [&](const Stage& stage) {
        #pragma unroll
        for (int tile = 0; tile < tiles * 2; ++tile) {
            #pragma unroll
            for (int half = 0; half < 2; ++half)
                sums[tile] = dot64(stage.activation[half], stage.weight[tile][half], sums[tile]);
        }
    };
    if constexpr (Pipeline) {
        Stage current = fetch(0);
        #pragma unroll 1
        for (int step = 1; step < 8; ++step) {
            const Stage next = fetch(step);
            consume(current);
            current = next;
        }
        consume(current);
    } else {
        #pragma unroll 2
        for (int step = 0; step < 8; ++step) consume(fetch(step));
    }
    __shared__ Accumulator partial[tiles * 2][64];
    if (wave == 1) {
        #pragma unroll
        for (int tile = 0; tile < tiles * 2; ++tile) partial[tile][lane] = sums[tile];
    }
    __syncthreads();
    if (wave == 0 && active) {
        const float scale = scales[token];
        #pragma unroll
        for (int tile = 0; tile < tiles; ++tile) {
            const auto gate = sums[tile] + partial[tile][lane];
            const auto up = sums[tile + tiles] + partial[tile + tiles][lane];
            #pragma unroll
            for (int element = 0; element < 4; ++element) {
                const int offset = column + tile * 16 + element * 4 + group;
                const auto factors = channels + expert * 512 + offset;
                const float logit = expand_bf(round_bf(gate[element] * scale * factors[0]));
                const float value = expand_bf(round_bf(up[element] * scale * factors[256]));
                const float activated = logit * __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(-logit * 1.4426950408889634f));
                products[(token * 11 + choice) * 256 + offset] = round_bf(expand_bf(round_bf(activated)) * value);
            }
        }
    }
    return;
}

template<int Width, bool Pipeline = false, bool Rotate = false, bool Persistent = false>
__global__ __launch_bounds__(128) void split_silu(
    const char* inputs, const char* weights, uint16_t* products, const float* scales,
    const float* channels, const unsigned* tokens, const int* experts, const int* count, int rows) {
    const int limit = *count / 16;
    for (int block = blockIdx.y; block < limit; block += gridDim.y) {
        split_tile<Width, Pipeline, Rotate>(inputs, weights, products, scales, channels, tokens, experts, block, rows);
        if constexpr (!Persistent) break;
        if (block + gridDim.y < limit) __syncthreads();
    }
}

template<int Width, int Waves>
__global__ __launch_bounds__(Waves * 64) void down_sum(
    const char* __restrict__ inputs, const char* __restrict__ weights, uint16_t* __restrict__ output,
    const float* __restrict__ scales, const float* __restrict__ channels, const float* __restrict__ scores,
    const int* __restrict__ routes, float factor) {
    const int token = blockIdx.y;
    const int column = blockIdx.x * Width;
    const int lane = threadIdx.x % 64;
    const int wave = threadIdx.x / 64;
    const int group = lane / 16;
    __shared__ uint16_t results[11][Width];
    for (int choice = wave; choice < 11; choice += Waves) {
        const int index = token * 11 + choice;
        const int expert = routes[index];
        const float scale = scores[index] * scales[index];
        const char* matrix = weights + expert * 524288 + column * 64 + lane * 16;
        Accumulator sums[Width / 16] = {};
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const uint4 activation = *reinterpret_cast<const uint4*>(inputs + index * 256 + step * 64 + group * 16);
            #pragma unroll
            for (int tile = 0; tile < Width / 16; ++tile) {
                const uint4 weight = *reinterpret_cast<const uint4*>(matrix + step * 131072 + tile * 1024);
                sums[tile] = dot64(activation, weight, sums[tile]);
            }
        }
        if (lane % 16 == 0) {
            #pragma unroll
            for (int tile = 0; tile < Width / 16; ++tile) {
                #pragma unroll
                for (int element = 0; element < 4; ++element) {
                    const int offset = tile * 16 + element * 4 + group;
                    results[choice][offset] = round_bf(sums[tile][element] * scale * channels[expert * 2048 + column + offset]);
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < Width) {
        float sum = 0;
        #pragma unroll
        for (int choice = 0; choice < 11; ++choice) sum += expand_bf(results[choice][threadIdx.x]);
        output[token * 2048 + column + threadIdx.x] = round_bf(sum * factor);
    }
    return;
}

template<int Width, int Warps>
__global__ __launch_bounds__(Warps * 64) void shared_down_sum(
    const char* __restrict__ inputs, const char* __restrict__ weights, uint16_t* __restrict__ output,
    const float* __restrict__ scales, const float* __restrict__ channels, const float* __restrict__ scores,
    const uint16_t* __restrict__ routed, int rows, float factor) {
    const int lane = threadIdx.x % 64;
    const int wave = threadIdx.x / 64;
    const int group = lane / 16;
    const int local = lane % 16;
    const int token = blockIdx.y * 16 + local;
    const int index = token * 11 + 10;
    const int column = (blockIdx.x * Warps + wave) * Width;
    const char* matrix = weights + 512 * 524288 + column * 64 + lane * 16;
    Accumulator sums[Width / 16] = {};
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        uint4 activation = {};
        if (token < rows) activation = *reinterpret_cast<const uint4*>(inputs + index * 256 + step * 64 + group * 16);
        #pragma unroll
        for (int tile = 0; tile < Width / 16; ++tile) {
            const uint4 weight = *reinterpret_cast<const uint4*>(matrix + step * 131072 + tile * 1024);
            sums[tile] = dot64(activation, weight, sums[tile]);
        }
    }
    __shared__ uint16_t shared[Warps][16][Width];
    if (token < rows) {
        const float scale = scales[index] * scores[index];
        #pragma unroll
        for (int tile = 0; tile < Width / 16; ++tile) {
            #pragma unroll
            for (int element = 0; element < 4; ++element) {
                const int offset = tile * 16 + element * 4 + group;
                shared[wave][local][offset] = round_bf(sums[tile][element] * scale * channels[512 * 2048 + column + offset]);
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (int slot = lane; slot < 16 * Width / 8; slot += 64) {
        const int write_row = slot / (Width / 8);
        const int destination = blockIdx.y * 16 + write_row;
        const int offset = slot % (Width / 8) * 8;
        if (destination < rows) {
            float total[8] = {};
            #pragma unroll
            for (int choice = 0; choice < 10; ++choice) {
                const uint4 values = *reinterpret_cast<const uint4*>(routed + (destination * 11 + choice) * 2048 + column + offset);
                #pragma unroll
                for (int part = 0; part < 8; ++part) total[part] += expand_bf(reinterpret_cast<const uint16_t*>(&values)[part]);
            }
            uint4 result;
            #pragma unroll
            for (int part = 0; part < 8; ++part) {
                const float value = total[part] + expand_bf(shared[wave][write_row][offset + part]);
                reinterpret_cast<uint16_t*>(&result)[part] = round_bf(value * factor);
            }
            *reinterpret_cast<uint4*>(output + destination * 2048 + column + offset) = result;
        }
    }
    return;
}

template<class Pack>
__global__ __launch_bounds__(64) void reduce_routes(const Pack* __restrict__ input,
    Pack* __restrict__ output, float factor) {
    constexpr int pairs = sizeof(Pack) / sizeof(unsigned);
    constexpr int columns = 1024 / pairs;
    const int row = blockIdx.y;
    const int column = blockIdx.x * 64 + threadIdx.x;
    Pack data[11];
    #pragma unroll
    for (int rank = 0; rank < 11; ++rank)
        data[rank] = input[(row * 11 + rank) * columns + column];
    Pack result;
    #pragma unroll
    for (int pair = 0; pair < pairs; ++pair) {
        float lower = 0.f;
        float upper = 0.f;
        #pragma unroll
        for (int rank = 0; rank < 11; ++rank) {
            const unsigned value = reinterpret_cast<const unsigned*>(&data[rank])[pair];
            lower += __uint_as_float(value << 16);
            upper += __uint_as_float(value & 0xffff0000u);
        }
        unsigned packed;
        asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(packed) : "v"(lower * factor), "v"(upper * factor));
        reinterpret_cast<unsigned*>(&result)[pair] = packed;
    }
    output[row * columns + column] = result;
    return;
}

extern "C" int sum_routes(const void* input, void* output, int rows, float factor, int width, hipStream_t stream) {
    if (rows < 1 || rows > 32) return -1;
    if (width == 2) reduce_routes<unsigned><<<dim3(16, rows), 64, 0, stream>>>(
        static_cast<const unsigned*>(input), static_cast<unsigned*>(output), factor);
    else if (width == 4) reduce_routes<uint2><<<dim3(8, rows), 64, 0, stream>>>(
        static_cast<const uint2*>(input), static_cast<uint2*>(output), factor);
    else if (width == 8) reduce_routes<uint4><<<dim3(4, rows), 64, 0, stream>>>(
        static_cast<const uint4*>(input), static_cast<uint4*>(output), factor);
    else return -1;
    return hipGetLastError();
}

extern "C" int shared_down(const char* inputs, const char* weights, uint16_t* output,
    const float* scales, const float* channels, const float* scores, const uint16_t* routed,
    int rows, float factor, int width, hipStream_t stream) {
    if (rows < 1 || rows > 32) return -1;
    const auto launch = [&](auto kernel, int columns) {
        kernel<<<dim3(2048 / columns, (rows + 15) / 16), 64, 0, stream>>>(
            inputs, weights, output, scales, channels, scores, routed, rows, factor);
    };
    if (width == 16) launch(shared_down_sum<16, 1>, 16);
    else if (width == 32) launch(shared_down_sum<32, 1>, 32);
    else return -1;
    return hipGetLastError();
}

extern "C" int fused_up(const char* inputs, const char* weights, unsigned* output,
    const float* scales, const float* channels, float* out_scales, const unsigned* tokens,
    const int* experts, const int* count, int rows, hipStream_t stream) {
    if (rows < 1 || rows > 32) return -1;
    up_silu_quant<1><<<rows * 11, 512, 0, stream>>>(inputs, weights, output, scales, channels, out_scales, tokens, experts, count, rows);
    return hipGetLastError();
}

extern "C" int striped_up(const char* inputs, const char* weights, unsigned* output,
    const float* scales, const float* channels, float* out_scales, const unsigned* tokens,
    const int* experts, const int* count, int rows, unsigned* scratch, int stripes, hipStream_t stream) {
    if (rows < 1 || rows > 32) return -1;
    const auto launch = [&](auto kernel) {
        kernel<<<dim3(rows * 11, stripes), 512 / stripes, 0, stream>>>(
            inputs, weights, scratch, scales, channels, out_scales, tokens, experts, count, rows);
    };
    if (stripes == 2) launch(up_silu_quant<2>);
    else if (stripes == 4) launch(up_silu_quant<4>);
    else if (stripes == 8) launch(up_silu_quant<8>);
    else if (stripes >= 22 && stripes <= 24) {
        const int blocks = rows * (stripes - 18);
        split_silu<16, true, true, true><<<dim3(16, blocks), 128, 0, stream>>>(inputs, weights,
            reinterpret_cast<uint16_t*>(scratch), scales, channels, tokens, experts, count, rows);
    }
    else if ((stripes >= 16 && stripes <= 21) || stripes == 32) {
        const auto kernel = stripes == 32 ? split_silu<32> :
            stripes == 17 || stripes == 21 ? split_silu<16, true> :
            stripes == 18 ? split_silu<16, false, true> :
            stripes == 19 ? split_silu<16, true, true> : split_silu<16>;
        kernel<<<dim3(stripes == 32 ? 8 : 16, rows * 11), 128, 0, stream>>>(inputs, weights,
            reinterpret_cast<uint16_t*>(scratch), scales, channels, tokens, experts, count, rows);
    }
    else return -1;
    const auto status = hipGetLastError();
    if (status != hipSuccess) return status;
    const int threads = stripes == 20 || stripes == 21 ? 64 : 256;
    quantize_products<<<(rows * 11 * 32 + threads - 1) / threads, threads, 0, stream>>>(reinterpret_cast<const uint4*>(scratch),
        reinterpret_cast<uint2*>(output), out_scales, rows * 11);
    return hipGetLastError();
}

extern "C" int fused_down(const char* inputs, const char* weights, uint16_t* output,
    const float* scales, const float* channels, const float* scores, const int* routes,
    int rows, float factor, int width, hipStream_t stream) {
    if (rows < 1 || rows > 32) return -1;
    if (width == 32) down_sum<32, 4><<<dim3(64, rows), 256, 0, stream>>>(inputs, weights, output, scales, channels, scores, routes, factor);
    else if (width == 64) down_sum<64, 4><<<dim3(32, rows), 256, 0, stream>>>(inputs, weights, output, scales, channels, scores, routes, factor);
    else return -1;
    return hipGetLastError();
}
