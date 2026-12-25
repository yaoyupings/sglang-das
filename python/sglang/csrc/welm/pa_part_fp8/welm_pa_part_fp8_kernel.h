// fp8-KV specialisation of the WeLM partial paged-attention kernel.
//
// Same contract as welm_pa_partial_kernel in welm_pa_part_kernel.h (partial
// outputs + per-partition (max, exp_sum) at the vendor tmp offsets), but the
// math follows the vendor's own fp8 decode kernel
// (csrc/flash_attn_cutlass/src/paged_attention_fp8_bhsd.hip):
//
//   * QK and PV run on the raw uint8 cache with the fp8 tensor-core mmac;
//     there is no per-byte dequantisation.
//   * The logit block stays fp8 in shared memory, so the softmax reads and
//     writes bytes instead of halves.
//   * q_vec/k_vec are intx4/intx2 (2 VGPR per 8 values) instead of
//     half4x2 (4 VGPR per 8 values).
//
// The last point is what the f16 path could not survive: at TP2 the fold is
// NH = H*MB = 60, and half4x2 q_vec alone is 128 VGPRs, which spills and costs
// 2x (NH=48 -> 530us, NH=60 -> 1028us at B=32).
//
// fp8 logits are coarser than f16 ones, but this is exactly the arithmetic the
// plain (non-dedup) fp8 decode already runs in production.
#pragma once

#include <ATen/dtk_macros.h>
#include <torch/extension.h>
#include "hip/hip_runtime.h"
// paged_attention_hip.h has no include guard: it is pulled in once by
// welm_pa_part_kernel.h, which the including translation unit already does.

// s_aux values are kept in scalar_t (bf16) shared memory, as in the generic
// kernel.
template <typename scalar_t, bool is_e4m3, int HEAD_SIZE, int BLOCK_SIZE,
          int NUM_THREADS, int REUSE_KV_TIMES>
__launch_bounds__(NUM_THREADS) __global__ void welm_pa_partial_kernel_fp8(
    scalar_t* __restrict__ out,          // [num_seqs, num_heads, head_size]
    scalar_t* __restrict__ out_tmp,      // vendor tmp layout
    const scalar_t* __restrict__ q,      // [B, H, head_size] (rows via q_rows)
    const uint8_t* __restrict__ k_cache,  // [num_blocks, kvh, block, head_size]
    const uint8_t* __restrict__ v_cache,  // [num_blocks, kvh, head_size, block]
    const int num_heads,
    const int num_kv_heads,
    const int* __restrict__ block_tables,
    const int* __restrict__ seq_lens,
    const int max_num_blocks_per_seq,
    const float* __restrict__ alibi_slopes,
    const int q_stride, const int kv_block_stride,
    int max_num_partitions, int PARTITION_SIZE,
    const scalar_t* __restrict__ s_aux_ptr, int mtp, bool has_abili,
    int window_size_left, int effective_right,
    int partition_window_size_left,
    const int* __restrict__ q_rows) {
#if !(defined(__gfx938__) || defined(__gfx92a__))
  // fp8 tensor-core mmac only exists on gfx938/gfx92a.  The fp8 KV deployment
  // is gfx938; on gfx936 (bf16-only part) an fp8 cache is not supported and
  // this build is a no-op rather than a second code path to maintain.
  return;
#else
  const int seq_idx = blockIdx.y;
  const int partition_idx = blockIdx.z;
  constexpr int kv_head_stride = BLOCK_SIZE * HEAD_SIZE;
  const int seq_len = __builtin_amdgcn_readfirstlane(seq_lens[seq_idx]);
  const PagedAttentionActiveRange active_range =
      get_paged_attention_active_range(
          seq_len, mtp, partition_window_size_left, BLOCK_SIZE,
          PARTITION_SIZE, partition_idx);
  const int num_seq_blocks = active_range.num_seq_blocks;
  const int num_active_partitions = active_range.num_active_partitions;
  if (num_active_partitions <= partition_idx) return;
  constexpr float scale = (HEAD_SIZE == 64 ? 0.125f
                          : (HEAD_SIZE == 128 ? 0.0883883476f
                             : (HEAD_SIZE == 192 ? 0.0721687836f : 0.0625f)))
                          * 1.4426950408889634;
  constexpr int NUM_WARPS = NUM_THREADS / WARP_SIZE;
  const int thread_idx = threadIdx.x;
  const int warp_idx = __builtin_amdgcn_readfirstlane(thread_idx / WARP_SIZE);
  const int lane = thread_idx % WARP_SIZE;
  const int rowid = lane % 16;
  const int rows = lane / 16;
  const int num_queries_per_kv = num_heads / num_kv_heads;
  const int kv_head_idx = blockIdx.x;
  const int head_idx = num_queries_per_kv / mtp * kv_head_idx;
  constexpr int reuse_group = (REUSE_KV_TIMES - 1) / 4 + 1;
  constexpr int Mloop = (REUSE_KV_TIMES - 1) / 16 + 1;
  extern __shared__ char shared_mem[];

  // q is staged into shared memory first (scalar_t, NH*HEAD_SIZE bytes*2) and
  // the logit block then reuses the same storage (fp8, NH*PARTITION_SIZE
  // bytes).  The host sizes shared_mem for the larger of the two --
  // HEAD_SIZE == PARTITION_SIZE == 256 here, so both are NH*256*2.
  uint8_t* logits = reinterpret_cast<uint8_t*>(shared_mem);
  float* s_max = reinterpret_cast<float*>(shared_mem + num_queries_per_kv * PARTITION_SIZE);
  float* s_logit = s_max + num_queries_per_kv * NUM_WARPS;
  float* max_out = s_logit + NUM_WARPS;
  float* expsum_out = max_out + num_queries_per_kv;

  __shared__ scalar_t smem_s_aux[64];
  if (s_aux_ptr != nullptr) {
    if (thread_idx < num_heads) smem_s_aux[thread_idx] = s_aux_ptr[thread_idx];
    __syncthreads();
  }

  const int* block_table = block_tables + seq_idx * max_num_blocks_per_seq;
  const scalar_t* q_ptr = q + seq_idx * q_stride + head_idx * HEAD_SIZE;

  float alibi_slope[reuse_group] = {0.f};
  if (has_abili) {
    for (int i = 0; i < reuse_group; i++) {
      int reuse_kv_idx = rows + i * 4;
      if (reuse_kv_idx < num_queries_per_kv)
        alibi_slope[i] = alibi_slopes[head_idx + reuse_kv_idx] * 1.4426950408889634;
    }
  }
  float qk_max[reuse_group];
  for (int i = 0; i < reuse_group; i++) qk_max[i] = -FLT_MAX;

  intx4 q_vec[Mloop][HEAD_SIZE / 64];
  scalar_t* s_q = reinterpret_cast<scalar_t*>(shared_mem);
  {
    int head_offset = HEAD_SIZE * num_queries_per_kv / mtp;
    for (int i = thread_idx * 8; i < num_queries_per_kv * HEAD_SIZE; i += NUM_THREADS * 8) {
      const int j = i / head_offset;
      if (q_rows != nullptr) {
        // Gathered queries: mtp slot j of virtual sequence seq_idx is row
        // q_rows[seq_idx*mtp + j] of q (q_stride apart); -1 = padding.
        const int row = q_rows[seq_idx * mtp + j];
        half4x2 val;
        val.data[0] = {0, 0, 0, 0};
        val.data[1] = {0, 0, 0, 0};
        if (row >= 0)
          val = *reinterpret_cast<const half4x2*>(q + (int64_t)row * q_stride
                                                  + head_idx * HEAD_SIZE + i % head_offset);
        *reinterpret_cast<half4x2*>(s_q + i) = val;
      } else {
        int qoffset = i / head_offset;
        qoffset *= num_kv_heads * head_offset;
        qoffset += i % head_offset;
        *reinterpret_cast<half4x2*>(s_q + i) = *reinterpret_cast<const half4x2*>(q_ptr + qoffset);
      }
    }
  }
  __syncthreads();
  for (int m = 0; m < Mloop; m++) {
    int head_idx_ = rowid + 16 * m;
    for (int i = 0; i < HEAD_SIZE / 64; i++) {
      q_vec[m][i] = {0, 0, 0, 0};
      if (head_idx_ < num_queries_per_kv) {
        auto q_temp = *reinterpret_cast<const half4x4*>(s_q + head_idx_ * HEAD_SIZE + (i * 4 + rows) * 16);
        scalar_t* q_temp_ptr = (scalar_t*)&q_temp;
        q_vec[m][i][0] = to_f8_from_f32<is_e4m3>(to_float(q_temp_ptr[0]), to_float(q_temp_ptr[1]),
                                                 to_float(q_temp_ptr[2]), to_float(q_temp_ptr[3]));
        q_vec[m][i][1] = to_f8_from_f32<is_e4m3>(to_float(q_temp_ptr[4]), to_float(q_temp_ptr[5]),
                                                 to_float(q_temp_ptr[6]), to_float(q_temp_ptr[7]));
        q_vec[m][i][2] = to_f8_from_f32<is_e4m3>(to_float(q_temp_ptr[8]), to_float(q_temp_ptr[9]),
                                                 to_float(q_temp_ptr[10]), to_float(q_temp_ptr[11]));
        q_vec[m][i][3] = to_f8_from_f32<is_e4m3>(to_float(q_temp_ptr[12]), to_float(q_temp_ptr[13]),
                                                 to_float(q_temp_ptr[14]), to_float(q_temp_ptr[15]));
      }
    }
  }
  __syncthreads();

  const int start_block_idx = active_range.start_block_idx;
  const int end_block_idx = active_range.end_block_idx;
  const int num_blocks = end_block_idx - start_block_idx;
  const int start_token_idx = start_block_idx * BLOCK_SIZE;
  const int end_token_idx = MIN(start_token_idx + num_blocks * BLOCK_SIZE, seq_len);
  const int num_tokens = end_token_idx - start_token_idx;

  // ---- QK^T on fp8 tensor cores -------------------------------------------
  {
    const uint8_t* k_ptr_base = k_cache + kv_head_idx * kv_head_stride;
    for (int block_idx = start_block_idx + warp_idx; block_idx < end_block_idx;
         block_idx += NUM_WARPS) {
      const int64_t physical_block_number = static_cast<int64_t>(block_table[block_idx]);
      #pragma unroll
      for (int b = 0; b < BLOCK_SIZE; b += 16) {
        const uint8_t* k_ptr = k_ptr_base + physical_block_number * kv_block_stride + b * HEAD_SIZE;
        float4_t qk_vec[Mloop];
        for (int m = 0; m < Mloop; m++) qk_vec[m] = {0, 0, 0, 0};
        intx4 k_vec[HEAD_SIZE / 64];
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int i = 0; i < HEAD_SIZE / 64; i++) {
          k_vec[i] = *reinterpret_cast<const intx4*>(k_ptr + i * 64 + rowid * HEAD_SIZE + rows * 16);
        }
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int i = 0; i < HEAD_SIZE / 64; i++) {
          intx2* k_vec_2 = (intx2*)(k_vec + i);
          for (int m = 0; m < Mloop; m++) {
            intx2* q_vec_2 = (intx2*)(&q_vec[m][i]);
            builtin_amdgcn_mmac_fp8<is_e4m3>(k_vec_2[0], q_vec_2[0], qk_vec[m]);
            builtin_amdgcn_mmac_fp8<is_e4m3>(k_vec_2[1], q_vec_2[1], qk_vec[m]);
          }
        }
        #pragma unroll
        for (int i = 0; i < reuse_group; i++) {
          int reuse_kv_idx = rows + i * 4;
          int m = reuse_kv_idx / 16;
          int ii = i % 4;
          if (reuse_kv_idx < num_queries_per_kv) {
            qk_vec[m][ii] *= scale;
            const int token_idx = block_idx * BLOCK_SIZE + rowid + b;
            if (has_abili) {
              float alibi = alibi_slope[i] * (token_idx - seq_len + 1);
              qk_vec[m][ii] += alibi;
            }
            // same causal/window semantics as the generic kernel: the query
            // position of fold slot reuse_kv_idx is seq_len - mtp + query_idx
            const int query_idx = reuse_kv_idx * mtp / num_queries_per_kv;
            const int query_pos = seq_len - mtp + query_idx;
            const bool mask_left = window_size_left >= 0 &&
                token_idx < query_pos - window_size_left;
            const bool mask_right = effective_right >= 0 &&
                token_idx > query_pos + effective_right;
            if (mask_left || mask_right) qk_vec[m][ii] = -INFINITY;
            if (token_idx >= seq_len) {
              int seq_len_pad = DIVIDE_ROUND_UP(seq_len, 8) * 8;
              logits[PARTITION_SIZE * reuse_kv_idx + token_idx - start_token_idx] =
                  (token_idx < seq_len_pad) ? 0xfc : 0;
            } else {
              uint8_t temp = to_f8_from_f32<is_e4m3>(qk_vec[m][ii]);
              logits[PARTITION_SIZE * reuse_kv_idx + token_idx - start_token_idx] = temp;
              if (!(mask_left || mask_right))
                qk_max[i] = fmaxf(qk_max[i], to_fp32_from_fp8<is_e4m3>(temp));
            }
          }
        }
      }
    }
  }

  // ---- softmax over the fp8 logit block -----------------------------------
  #pragma unroll
  for (int mask = 8; mask >= 1; mask /= 2) {
    #pragma unroll
    for (int r = 0; r < reuse_group; r++) qk_max[r] = fmaxf(qk_max[r], __shfl_xor(qk_max[r], mask));
  }
  #pragma unroll
  for (int r = 0; r < reuse_group; r++) {
    if (rowid == 0 && r * 4 + rows < num_queries_per_kv)
      s_max[(r * 4 + rows) * NUM_WARPS + warp_idx] = qk_max[r];
  }
  __syncthreads();

  using f8x8_t = __attribute__((__vector_size__(8 * sizeof(uint8_t)))) uint8_t;
  using f32x8_t = __attribute__((__vector_size__(8 * sizeof(float)))) float;

  if (PARTITION_SIZE == 256) {
    for (int lineid = warp_idx; lineid < REUSE_KV_TIMES / 2; lineid += NUM_WARPS) {
      int half_lane = lane % 32;
      int which_half = lane / 32;
      int real_line = lineid * 2 + which_half;
      if (real_line < num_queries_per_kv) {
        float qk_max_tmp;
        float exp_sum = 0;
        if (half_lane == 0) {
          int smax_offset = real_line * 4;
          qk_max_tmp = s_max[smax_offset];
          for (int i = 1; i < 4; i++) qk_max_tmp = fmaxf(qk_max_tmp, s_max[smax_offset + i]);
        }
        qk_max_tmp = __shfl(qk_max_tmp, which_half * 32);
        int seq_len_pad = DIVIDE_ROUND_UP(num_tokens, 8);
        float sink_contrib = 0.f;
        if (s_aux_ptr != nullptr && partition_idx == 0) {
          float s_aux_val = to_float(smem_s_aux[head_idx + real_line]);
          sink_contrib = __builtin_amdgcn_exp2f(s_aux_val * 1.4426950408889634 - qk_max_tmp);
        }
        f32x8_t logit32;
        if (half_lane < seq_len_pad) {
          f8x8_t logit8 = *reinterpret_cast<f8x8_t*>(
              logits + lineid / NUM_WARPS * NUM_WARPS * 2 * PARTITION_SIZE + thread_idx * 8);
          int* logit8x4 = (int*)&logit8;
          for (int ii = 0; ii < 2; ii++) {
            float4_t temp = to_fp32_from_fp8<is_e4m3>(logit8x4[ii]);
            for (int kk = 0; kk < 4; kk++) {
              logit32[ii * 4 + kk] = __builtin_amdgcn_exp2f(temp[kk] - qk_max_tmp);
              exp_sum += logit32[ii * 4 + kk];
            }
          }
        }
        for (int mask = 16; mask >= 1; mask /= 2) exp_sum += __shfl_xor(exp_sum, mask);
        exp_sum += sink_contrib;
        const float inv_sum = __fdividef(1.f, exp_sum + 1e-6f);
        if (half_lane < seq_len_pad) {
          f8x8_t logit8;
          int* logit8x4 = (int*)&logit8;
          for (int ii = 0; ii < 2; ii++) {
            logit8x4[ii] = to_f8_from_f32<is_e4m3>(logit32[ii * 4] * inv_sum,
                                                   logit32[ii * 4 + 1] * inv_sum,
                                                   logit32[ii * 4 + 2] * inv_sum,
                                                   logit32[ii * 4 + 3] * inv_sum);
          }
          *reinterpret_cast<f8x8_t*>(
              logits + lineid / NUM_WARPS * NUM_WARPS * 2 * PARTITION_SIZE + thread_idx * 8) = logit8;
          if (half_lane == 0) {
            max_out[real_line] = qk_max_tmp;
            expsum_out[real_line] = exp_sum;
          }
        }
      }
    }
  } else if (PARTITION_SIZE == 512) {
    for (int lineid = warp_idx; lineid < num_queries_per_kv; lineid += NUM_WARPS) {
      if (lineid < num_queries_per_kv) {
        float qk_max_tmp;
        float exp_sum = 0;
        if (lane == 0) {
          int smax_offset = lineid * 4;
          qk_max_tmp = s_max[smax_offset];
          for (int i = 1; i < 4; i++) qk_max_tmp = fmaxf(qk_max_tmp, s_max[smax_offset + i]);
        }
        qk_max_tmp = __shfl(qk_max_tmp, 0);
        int seq_len_pad = DIVIDE_ROUND_UP(num_tokens, 8);
        float sink_contrib = 0.f;
        if (s_aux_ptr != nullptr && partition_idx == 0) {
          float s_aux_val = to_float(smem_s_aux[head_idx + lineid]);
          sink_contrib = __builtin_amdgcn_exp2f(s_aux_val * 1.4426950408889634 - qk_max_tmp);
        }
        f32x8_t logit32;
        if (lane < seq_len_pad) {
          f8x8_t logit8 = *reinterpret_cast<f8x8_t*>(
              logits + lineid / NUM_WARPS * NUM_WARPS * PARTITION_SIZE + thread_idx * 8);
          int* logit8x4 = (int*)&logit8;
          for (int ii = 0; ii < 2; ii++) {
            float4_t temp = to_fp32_from_fp8<is_e4m3>(logit8x4[ii]);
            for (int kk = 0; kk < 4; kk++) {
              logit32[ii * 4 + kk] = __builtin_amdgcn_exp2f(temp[kk] - qk_max_tmp);
              exp_sum += logit32[ii * 4 + kk];
            }
          }
        }
        for (int mask = 32; mask >= 1; mask /= 2) exp_sum += __shfl_xor(exp_sum, mask);
        exp_sum += sink_contrib;
        const float inv_sum = __fdividef(1.f, exp_sum + 1e-6f);
        if (lane < seq_len_pad) {
          f8x8_t logit8;
          int* logit8x4 = (int*)&logit8;
          for (int ii = 0; ii < 2; ii++) {
            logit8x4[ii] = to_f8_from_f32<is_e4m3>(logit32[ii * 4] * inv_sum,
                                                   logit32[ii * 4 + 1] * inv_sum,
                                                   logit32[ii * 4 + 2] * inv_sum,
                                                   logit32[ii * 4 + 3] * inv_sum);
          }
          *reinterpret_cast<f8x8_t*>(
              logits + lineid / NUM_WARPS * NUM_WARPS * PARTITION_SIZE + thread_idx * 8) = logit8;
          if (lane == 0) {
            max_out[lineid] = qk_max_tmp;
            expsum_out[lineid] = exp_sum;
          }
        }
      }
    }
  }
  __syncthreads();

  // ---- P V on fp8 tensor cores --------------------------------------------
  constexpr int NUM_ROWS_PER_THREAD = DIVIDE_ROUND_UP(HEAD_SIZE, 16 * NUM_WARPS);
  float4_t accs[Mloop][NUM_ROWS_PER_THREAD];
  for (int m = 0; m < Mloop; m++)
    for (int i = 0; i < NUM_ROWS_PER_THREAD; i++) accs[m][i] = {0.f, 0.f, 0.f, 0.f};
  constexpr int vecsize = BLOCK_SIZE / 32;
  using int_vec = int2vec<vecsize>;
  for (int block_idx = start_block_idx; block_idx < end_block_idx; block_idx++) {
    const int64_t physical_block_number = static_cast<int64_t>(block_table[block_idx]);
    const int token_idx = block_idx * BLOCK_SIZE + rows * (BLOCK_SIZE / 4);
    intx2 logits_vec[Mloop][vecsize];
    for (int m = 0; m < Mloop; m++)
      for (int i = 0; i < vecsize; i++) logits_vec[m][i] = {0, 0};
    for (int m = 0; m < Mloop; m++) {
      int real_row = rowid + m * 16;
      if (real_row < num_queries_per_kv) {
        for (int k = 0; k < vecsize; k++) {
          logits_vec[m][k] = *reinterpret_cast<intx2*>(
              logits + real_row * PARTITION_SIZE + token_idx - start_token_idx + k * 8);
        }
      }
    }
    const uint8_t* v_ptr = v_cache + physical_block_number * kv_block_stride +
                          kv_head_idx * kv_head_stride;
    if (block_idx < num_seq_blocks - 1) {
      #pragma unroll
      for (int i = 0; i < NUM_ROWS_PER_THREAD; i++) {
        int offset = i * HEAD_SIZE / NUM_ROWS_PER_THREAD
                   + warp_idx * HEAD_SIZE / NUM_ROWS_PER_THREAD / NUM_WARPS
                   + rows * 8 * vecsize * HEAD_SIZE + rowid;
        int_vec v_vec;
        uint8_t* p = (uint8_t*)&v_vec;
        for (int ii = 0; ii < 8 * vecsize; ii++) p[ii] = v_ptr[offset + ii * HEAD_SIZE];
        for (int ii = 0; ii < vecsize; ii++)
          for (int m = 0; m < Mloop; m++)
            builtin_amdgcn_mmac_fp8<is_e4m3>(v_vec.data[ii], logits_vec[m][ii], accs[m][i]);
      }
    } else {
      #pragma unroll
      for (int i = 0; i < NUM_ROWS_PER_THREAD; i++) {
        int offset = i * HEAD_SIZE / NUM_ROWS_PER_THREAD
                   + warp_idx * HEAD_SIZE / NUM_ROWS_PER_THREAD / NUM_WARPS
                   + rows * 8 * vecsize * HEAD_SIZE + rowid;
        int_vec v_vec;
        uint8_t* p = (uint8_t*)&v_vec;
        for (int ii = 0; ii < 8 * vecsize; ii++)
          p[ii] = token_idx + ii < seq_len ? v_ptr[offset + ii * HEAD_SIZE] : 0;
        for (int ii = 0; ii < vecsize; ii++)
          for (int m = 0; m < Mloop; m++)
            builtin_amdgcn_mmac_fp8<is_e4m3>(v_vec.data[ii], logits_vec[m][ii], accs[m][i]);
      }
    }
  }

  // ---- partial outputs ----------------------------------------------------
  {
    int out_offset = max_num_partitions * HEAD_SIZE;
    scalar_t* out_ptr_base = out_tmp + out_tmp_offset + seq_idx * num_heads * out_offset
                           + head_idx * out_offset + partition_idx * HEAD_SIZE;
    int head_offset = num_queries_per_kv / mtp;
    for (int g = 0; g < reuse_group; g++) {
      int reusekvid = g * 4 + rows;
      if (reusekvid < num_queries_per_kv) {
        int out_head = reusekvid / head_offset * num_kv_heads * head_offset + reusekvid % head_offset;
        scalar_t* out_ptr = out_ptr_base + out_head * out_offset;
        for (int i = 0; i < NUM_ROWS_PER_THREAD; i++) {
          const int row_idx = rowid + 16 * warp_idx + i * WARP_SIZE;
          from_float(*(out_ptr + row_idx), accs[reusekvid / 16][i][g % 4]);
        }
      }
    }
    if (thread_idx < num_queries_per_kv) {
      int out_head = thread_idx / head_offset * num_kv_heads * head_offset + thread_idx % head_offset;
      int offset = seq_idx * num_heads * max_num_partitions
                 + (head_idx + out_head) * max_num_partitions + partition_idx;
      float* exp_sums = reinterpret_cast<float*>(out_tmp);
      float* max_logits = reinterpret_cast<float*>(out_tmp + max_tmp_offset);
      *(exp_sums + offset) = expsum_out[thread_idx];
      *(max_logits + offset) = max_out[thread_idx];
    }
  }
#endif
}
