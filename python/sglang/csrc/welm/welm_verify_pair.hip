#define WELM_QUERY_ONCE
#define welm_dec_packed_partial_launch welm_dec_unpaired_launch
#include "welm_hip_dec.hip"
#undef welm_dec_packed_partial_launch

__global__ __launch_bounds__(256) void verify_pair(
    const uint4* queries, const uint8_t* keys, const uint8_t* values,
    const int* table, const int* lengths, float* output, float* lse,
    long table_stride, int splits) {
  const int batch = 2 * blockIdx.x, slot = blockIdx.y;
  const int start = slot * 512;
  const int limit = lengths[batch + 1];
  if (start >= limit) return;
  const int wave = threadIdx.x >> 6, lane = threadIdx.x & 63;
  const int head = lane & 15, group = lane >> 4;
  const int token = 16 * (head >> 2) + 4 * wave + (head & 3);
  __shared__ uint4 packed[2][8][64];
  __shared__ float4 maxima[2][16];
  __shared__ uint4 high[2][64], low[2][64];
  float scales[2], running_max[2], sums[2];
  f4 accum[2][4] = {};
  const int ends[2] = {lengths[batch], limit};
#pragma unroll
  for (int row = 0; row < 2; ++row) {
    const uint4* source = queries + (batch + row) * 516;
    scales[row] = reinterpret_cast<const float*>(source + 512)[head];
    running_max[row] = -INFINITY;
    sums[row] = 0.f;
#pragma unroll
    for (int part = 0; part < 2; ++part)
      packed[row][2 * wave + part][lane] = source[(2 * wave + part) * 64 + lane];
  }
  __syncthreads();
  for (int offset = start; offset < min(start + 512, limit); offset += 64) {
    const long page = table[batch * table_stride + offset / 64];
    const auto key = reinterpret_cast<const uint4*>(keys + page * 16384 + token * 256 + group * 16);
    const auto value = reinterpret_cast<const uint4*>(values + page * 16384 + head * 64 + group * 16);
    uint4 key_tiles[4], value_tiles[4];
#ifdef WELM_PAIR_BARRIERS
    f4 scores[2];
    float factors[2];
#endif
#pragma unroll
    for (int tile = 0; tile < 4; ++tile) {
      key_tiles[tile] = key[tile * 4];
      value_tiles[tile] = value[(wave * 4 + tile) * 64];
    }
#pragma unroll
    for (int row = 0; row < 2; ++row) {
      f4 main_score = {}, residual = {};
#pragma unroll
      for (int part = 0; part < 8; ++part) {
        const uint4 query = packed[row][part][lane];
        const c8 fragment = reinterpret_cast<const c8*>(key_tiles)[part];
        main_score = mm8(reinterpret_cast<const c8*>(&query)[0], fragment, main_score);
        residual = mm8(reinterpret_cast<const c8*>(&query)[1], fragment, residual);
      }
      f4 score = main_score + residual;
      float maximum = -INFINITY;
#pragma unroll
      for (int index = 0; index < 4; ++index) {
        score[index] = offset + 16 * group + 4 * wave + index < ends[row] ? score[index] * scales[row] : -INFINITY;
        maximum = fmaxf(maximum, score[index]);
      }
      maximum = fmaxf(maximum, shfl_xor(maximum, 16));
      maximum = fmaxf(maximum, shfl_xor(maximum, 32));
      if (!group) reinterpret_cast<float*>(&maxima[row][head])[wave] = maximum;
#ifdef WELM_PAIR_BARRIERS
      scores[row] = score;
    }
    __syncthreads();
#pragma unroll
    for (int row = 0; row < 2; ++row) {
      const f4 score = scores[row];
      float maximum;
#else
      __syncthreads();
#endif
      const float4 across = maxima[row][head];
      maximum = fmaxf(running_max[row], fmaxf(fmaxf(across.x, across.y), fmaxf(across.z, across.w)));
      const float safe = maximum == -INFINITY ? 0.f : maximum;
      const float alpha = exp2f(running_max[row] - safe);
      running_max[row] = maximum;
      float prob[4], total = 0.f;
#pragma unroll
      for (int index = 0; index < 4; ++index) {
        prob[index] = exp2f(score[index] - safe);
        total += prob[index];
      }
      sums[row] = sums[row] * alpha + total;
      uint32_t upper = 0, lower = 0;
      split2(prob[0] * 256.f, prob[1] * 256.f, upper, lower, 0);
      split2(prob[2] * 256.f, prob[3] * 256.f, upper, lower, 1);
      reinterpret_cast<uint32_t*>(&high[row][lane])[wave] = upper;
      reinterpret_cast<uint32_t*>(&low[row][lane])[wave] = lower;
#ifdef WELM_PAIR_BARRIERS
      factors[row] = alpha;
    }
    __syncthreads();
#pragma unroll
    for (int row = 0; row < 2; ++row) {
      const float alpha = factors[row];
#else
      __syncthreads();
#endif
      const uint4 primary = high[row][lane], correction = low[row][lane];
#pragma unroll
      for (int tile = 0; tile < 4; ++tile) {
        f4 result = accum[row][tile] * alpha;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const c8 fragment = reinterpret_cast<const c8*>(&value_tiles[tile])[half];
          result = mm8(reinterpret_cast<const c8*>(&primary)[half], fragment, result);
          result = mm8(reinterpret_cast<const c8*>(&correction)[half], fragment, result);
        }
        accum[row][tile] = result;
      }
    }
  }
#pragma unroll
  for (int row = 0; row < 2; ++row) {
    float sum = sums[row] + shfl_xor(sums[row], 16);
    sum += shfl_xor(sum, 32);
    if (!group) reinterpret_cast<float*>(&maxima[row][head])[wave] = sum;
  }
  __syncthreads();
  if (head >= 12) return;
#pragma unroll
  for (int row = 0; row < 2; ++row) {
    if (start >= ends[row]) continue;
    const float4 across = maxima[row][head];
    const float total = across.x + across.y + across.z + across.w;
    const int index = ((batch + row) * 12 + head) * splits + slot;
    const float inverse = 1.f / (256.f * total);
#pragma unroll
    for (int tile = 0; tile < 4; ++tile)
      reinterpret_cast<f4*>(output + index * 256)[group + 4 * (wave * 4 + tile)] = accum[row][tile] * inverse;
    if (!wave && !group) {
      float scaled;
      asm("v_mul_f32 %0, 0x3f317218, %1" : "=v"(scaled) : "v"(running_max[row]));
      lse[index] = scaled + logf(total);
    }
  }
}

extern "C" int welm_dec_packed_partial_launch(
    int mode, int chunk, int rows, int splits, const void* queries, const void* keys,
    const void* values, const void* table, const void* lengths, void* output, void* lse,
    float scale, long query_batch, long query_head, long key_batch, long key_head,
    long key_token, long value_batch, long value_head, long value_column, long table_stride,
    long output_batch, long output_head, long output_split, long lse_batch, long lse_head,
    int groups, int heads, int window, hipStream_t stream) {
  if (mode != 3 || chunk != 8 || groups != 1 || heads != 12 || window != -1 || rows % 2 ||
      key_batch != 16384 || value_batch != 16384 || key_token != 256 || value_column != 64 ||
      output_batch != 12 * splits * 256 || output_head != splits * 256 || output_split != 256 ||
      lse_batch != 12 * splits || lse_head != splits) return -1;
  verify_pair<<<dim3(rows / 2, splits), 256, 0, stream>>>(
      (const uint4*)queries, (const uint8_t*)keys, (const uint8_t*)values, (const int*)table,
      (const int*)lengths, (float*)output, (float*)lse, table_stride, splits);
  return hipGetLastError();
}
