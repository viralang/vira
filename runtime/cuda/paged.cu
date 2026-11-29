// PagedAttention over an FP16 KV block pool, per-token RoPE + scatter write, CoW block copy,
// and row gather for selective LM-head projection.
// Source of runtime/vira_cuda_paged_ptx.h (python3 runtime/cuda/build_ptx.py).
//
// Block pool layout: k_pool and v_pool are [num_blocks * page_size, kv_dim] row-major in IEEE
// half (unsigned short), where physical row = block_id * page_size + page_offset.

#define PG_WARP 32
#define PG_THREADS 256
#define PG_WARPS (PG_THREADS / PG_WARP)
#define PG_MAX_D 8 // head_dim / 32 values per lane: head_dim <= 256
#define PG_NEG_INF __int_as_float((int)0xff800000)

#ifdef VL_EMULATE
#include "emulate.h"
#else
#define VL_SYNC() __syncthreads()
__device__ __forceinline__ float pg_h2f(unsigned short h) {
  float f;
  asm("{ cvt.f32.f16 %0, %1; }" : "=f"(f) : "h"(h));
  return f;
}
__device__ __forceinline__ unsigned short pg_f2h(float f) {
  unsigned short h;
  asm("{ cvt.rn.f16.f32 %0, %1; }" : "=h"(h) : "f"(f));
  return h;
}
__device__ __forceinline__ float pg_wsum(float v) {
#pragma unroll
  for (int o = PG_WARP / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float pg_rsqrt(float x) { return rsqrtf(x); }
#endif

#ifdef VL_EMULATE
#define pg_h2f vl_h2f
#define pg_f2h vl_f2h
#define pg_wsum vl_wsum
#define pg_rsqrt vl_rsqrt_approx
#endif

// Fused per-token RoPE (positions[t], NeoX or normal adjacent pairs, partial n_rot <= head_dim)
// on q_heads [T * n_heads, head_dim] and k_heads [T * n_kv_heads, head_dim], plus scatter write
// of k_heads[t] and v[t, kv_dim] into physical slot slot_map[t] of FP16 k_pool and v_pool.
// Grid (T, 1), block 256.
extern "C" __global__ void __launch_bounds__(PG_THREADS)
vira_cu_paged_rope_and_write_f16(float *__restrict__ q_heads, float *__restrict__ k_heads,
                                 const float *__restrict__ v, unsigned short *__restrict__ k_pool,
                                 unsigned short *__restrict__ v_pool, const int *__restrict__ positions,
                                 const int *__restrict__ slot_map, int T, int n_heads, int n_kv_heads,
                                 int head_dim, int n_rot, int neox, float freq_base, float freq_scale) {
  const int t = blockIdx.x;
  if (t >= T) return;
  const int tid = threadIdx.x;
  const int pos = positions[t];
  const int phys_row = slot_map[t];
  const int kv_dim = n_kv_heads * head_dim;
  const int half_rot = n_rot / 2;

  // 1. RoPE on q_heads[t * n_heads .. (t + 1) * n_heads]
  if (half_rot > 0) {
    const int q_pairs = n_heads * half_rot;
    for (int idx = tid; idx < q_pairs; idx += PG_THREADS) {
      const int h = idx / half_rot;
      const int i = idx - h * half_rot;
      const float theta = ((float)pos * freq_scale) * powf(freq_base, -2.0f * (float)i / (float)n_rot);
      const float c = cosf(theta);
      const float s = sinf(theta);
      float *row = q_heads + ((size_t)t * n_heads + h) * head_dim;
      if (neox) {
        const float x0 = row[i], x1 = row[i + half_rot];
        row[i] = x0 * c - x1 * s;
        row[i + half_rot] = x0 * s + x1 * c;
      } else {
        const float x0 = row[2 * i], x1 = row[2 * i + 1];
        row[2 * i] = x0 * c - x1 * s;
        row[2 * i + 1] = x0 * s + x1 * c;
      }
    }

    // 2. RoPE on k_heads[t * n_kv_heads .. (t + 1) * n_kv_heads]
    const int k_pairs = n_kv_heads * half_rot;
    for (int idx = tid; idx < k_pairs; idx += PG_THREADS) {
      const int h = idx / half_rot;
      const int i = idx - h * half_rot;
      const float theta = ((float)pos * freq_scale) * powf(freq_base, -2.0f * (float)i / (float)n_rot);
      const float c = cosf(theta);
      const float s = sinf(theta);
      float *row = k_heads + ((size_t)t * n_kv_heads + h) * head_dim;
      if (neox) {
        const float x0 = row[i], x1 = row[i + half_rot];
        row[i] = x0 * c - x1 * s;
        row[i + half_rot] = x0 * s + x1 * c;
      } else {
        const float x0 = row[2 * i], x1 = row[2 * i + 1];
        row[2 * i] = x0 * c - x1 * s;
        row[2 * i + 1] = x0 * s + x1 * c;
      }
    }
  }
  VL_SYNC();

  // 3. Coalesced FP16 scatter write of rotated K and V into physical pool slot
  if (phys_row >= 0) {
    const float *k_src = k_heads + (size_t)t * kv_dim;
    const float *v_src = v + (size_t)t * kv_dim;
    unsigned short *k_dst = k_pool + (size_t)phys_row * kv_dim;
    unsigned short *v_dst = v_pool + (size_t)phys_row * kv_dim;
    for (int c = tid; c < kv_dim; c += PG_THREADS) {
      k_dst[c] = pg_f2h(k_src[c]);
      v_dst[c] = pg_f2h(v_src[c]);
    }
  }
}

// Copy-on-Write block clone: copies n_rows (1..page_size) rows from src_block to dst_block
// inside k_pool and v_pool. Grid ((n_elems + 255) / 256, 1), block 256.
extern "C" __global__ void vira_cu_paged_copy_block_f16(unsigned short *__restrict__ k_pool,
                                                        unsigned short *__restrict__ v_pool,
                                                        int dst_block, int src_block,
                                                        int page_size, int kv_dim, int n_rows) {
  const long long n = (long long)n_rows * kv_dim;
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const size_t dst_off = (size_t)dst_block * page_size * kv_dim + (size_t)i;
  const size_t src_off = (size_t)src_block * page_size * kv_dim + (size_t)i;
  k_pool[dst_off] = k_pool[src_off];
  if (v_pool != nullptr) {
    v_pool[dst_off] = v_pool[src_off];
  }
}

// Selective row gather: dst[r, cols] = src[row_idx[r], cols] for r < n_out.
// Avoids projecting intermediate prefill tokens through the vocabulary LM head.
extern "C" __global__ void vira_cu_paged_gather_rows_f32(const float *__restrict__ src,
                                                         float *__restrict__ dst,
                                                         const int *__restrict__ row_idx,
                                                         int n_out, int cols) {
  const long long n = (long long)n_out * cols;
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int r = (int)(i / cols);
  const int c = (int)(i - (long long)r * cols);
  const int src_r = row_idx[r];
  dst[i] = src[(size_t)src_r * cols + c];
}

// Unified Ragged + Paged GQA Attention over an FP16 block pool.
// Serves BOTH batched 1-token decode AND mixed ragged chunked-prefill + decode in one launch:
//   q:            [T * n_heads, head_dim] (float32)
//   k_pool/v_pool:[num_blocks * page_size, kv_dim] (FP16)
//   q_seq_id:     [T] sequence index b (0 .. B - 1) for query token t
//   q_max_kv:     [T] causal KV length visible to query token t (pos[t] + 1)
//   block_tables: [B * max_blocks] physical block IDs for sequence b
//   sinks:        optional [n_heads] attention sink logits (NULL when has_sinks == 0)
// Grid (n_heads, T), block 256.
extern "C" __global__ void __launch_bounds__(PG_THREADS)
vira_cu_paged_attn_ragged_f16(const float *__restrict__ q, const unsigned short *__restrict__ k_pool,
                              const unsigned short *__restrict__ v_pool, float *__restrict__ out,
                              const int *__restrict__ q_seq_id, const int *__restrict__ q_max_kv,
                              const int *__restrict__ block_tables, const float *__restrict__ sinks,
                              int n_heads, int kv_mul, int head_dim, int kv_dim, int T,
                              int max_blocks, int page_size, float scale, int window,
                              float softcap, int has_sinks) {
  __shared__ float s_m[PG_WARPS], s_l[PG_WARPS];
  __shared__ float s_acc[PG_WARPS][PG_MAX_D * PG_WARP];
  const int h = blockIdx.x, t = blockIdx.y;
  if (h >= n_heads || t >= T) return;
  const int tid = threadIdx.x, lane = tid & (PG_WARP - 1), wp = tid / PG_WARP;
  const int nd = (head_dim + PG_WARP - 1) / PG_WARP;
  const int kvh = h / kv_mul;
  const int seq_b = q_seq_id[t];
  const int n_keys = q_max_kv[t];
  int lo = 0;
  if (window > 0 && n_keys > window) lo = n_keys - window;
  const int *bt = block_tables + (size_t)seq_b * max_blocks;

  const float *qr = q + ((size_t)t * n_heads + h) * head_dim;
  const float q_scale = scale;
  float qv[PG_MAX_D], acc[PG_MAX_D];
#pragma unroll
  for (int i = 0; i < PG_MAX_D; i++) {
    const int d = lane + PG_WARP * i;
    qv[i] = (i < nd && d < head_dim) ? qr[d] * q_scale : 0.0f;
    acc[i] = 0.0f;
  }

  float m = PG_NEG_INF, l = 0.0f;
  for (int j = lo + wp; j < n_keys; j += PG_WARPS) {
    const int phys_blk = bt[j / page_size];
    const int blk_off = j % page_size;
    const size_t phys_row = (size_t)phys_blk * page_size + (size_t)blk_off;
    const unsigned short *kr = k_pool + phys_row * kv_dim + (size_t)kvh * head_dim;
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < PG_MAX_D; i++) {
      const int d = lane + PG_WARP * i;
      if (i < nd && d < head_dim) s += qv[i] * pg_h2f(kr[d]);
    }
    s = pg_wsum(s);
    if (softcap > 0.0f) {
      s = softcap * tanhf(s / softcap);
    }
    const float mn = fmaxf(m, s);
    const float corr = __expf(m - mn), p = __expf(s - mn);
    l = l * corr + p;
    const unsigned short *vr = v_pool + phys_row * kv_dim + (size_t)kvh * head_dim;
#pragma unroll
    for (int i = 0; i < PG_MAX_D; i++) {
      const int d = lane + PG_WARP * i;
      if (i < nd && d < head_dim) acc[i] = acc[i] * corr + p * pg_h2f(vr[d]);
    }
    m = mn;
  }

  if (lane == 0) {
    s_m[wp] = m;
    s_l[wp] = l;
  }
#pragma unroll
  for (int i = 0; i < PG_MAX_D; i++) s_acc[wp][lane + PG_WARP * i] = acc[i];
  VL_SYNC();

  if (wp == 0) {
    float M_ = (has_sinks && sinks != NULL) ? sinks[h] : PG_NEG_INF;
    for (int w = 0; w < PG_WARPS; w++) M_ = fmaxf(M_, s_m[w]);
    float L = (has_sinks && sinks != NULL && M_ != PG_NEG_INF) ? __expf(sinks[h] - M_) : 0.0f;
    float o[PG_MAX_D];
#pragma unroll
    for (int i = 0; i < PG_MAX_D; i++) o[i] = 0.0f;
    for (int w = 0; w < PG_WARPS; w++) {
      if (s_l[w] == 0.0f) continue;
      const float c = __expf(s_m[w] - M_);
      L += s_l[w] * c;
#pragma unroll
      for (int i = 0; i < PG_MAX_D; i++) o[i] += s_acc[w][lane + PG_WARP * i] * c;
    }
    float *orow = out + ((size_t)t * n_heads + h) * head_dim;
    const float inv = L > 0.0f ? (1.0f / L) : 0.0f;
#pragma unroll
    for (int i = 0; i < PG_MAX_D; i++) {
      const int d = lane + PG_WARP * i;
      if (i < nd && d < head_dim) orow[d] = o[i] * inv;
    }
  }
}

// ============================================================================
// Paged Multi-Head Latent Attention (MLA: DeepSeek-V2 / V3 / R1 / V3.2 / Kimi-K2)
// Latent pool `cache_pool` is [num_blocks * page_size, kv_lora + rope] in FP16.
// ============================================================================

__device__ __forceinline__ void pg_mla_yarn_cs(int pair_idx, int pos, int n_rot,
                                               float freq_base, float freq_scale,
                                               float ext_factor, float attn_factor,
                                               float corr0, float corr1,
                                               float &cs, float &sn) {
  const float theta_extrap = (float)pos * powf(freq_base, -(2.0f * (float)pair_idx) / (float)n_rot);
  const float theta_interp = freq_scale * theta_extrap;
  float th = theta_interp;
  float mscale = attn_factor;
  if (ext_factor != 0.0f) {
    float denom = corr1 - corr0;
    if (denom < 0.001f) denom = 0.001f;
    float y = ((float)pair_idx - corr0) / denom;
    float ramp = 1.0f - fminf(1.0f, fmaxf(0.0f, y));
    float mix = ramp * ext_factor;
    th = theta_interp * (1.0f - mix) + theta_extrap * mix;
    mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
  }
  cs = cosf(th) * mscale;
  sn = sinf(th) * mscale;
}

// Paged MLA stage 1: RMSNorm(kvpe[t, 0..kv_lora]) | YaRN-RoPE(kvpe[t, kv_lora..], positions[t])
// scattered in FP16 to physical row slot_map[t] of `cache_pool`. Grid (T, 1), block 256.
extern "C" __global__ void __launch_bounds__(PG_THREADS)
vira_cu_paged_mla_kv_store_f16(const float *__restrict__ kvpe, const float *__restrict__ kv_norm_w,
                               unsigned short *__restrict__ cache_pool,
                               const int *__restrict__ positions, const int *__restrict__ slot_map,
                               int T, int kv_lora, int rope, float eps,
                               float freq_base, float freq_scale, float ext_factor,
                               float attn_factor, float corr0, float corr1) {
  __shared__ float sdata[PG_THREADS];
  const int t = (int)blockIdx.x;
  if (t >= T) return;
  const int phys_row = slot_map[t];
  if (phys_row < 0) return;
  const int tid = (int)threadIdx.x;
  const int pos = positions[t];
  const int stride = kv_lora + rope;
  const float *src = kvpe + (size_t)t * (size_t)stride;
  unsigned short *dst = cache_pool + (size_t)phys_row * (size_t)stride;

  float acc = 0.0f;
  for (int c = tid; c < kv_lora; c += PG_THREADS) {
    const float v = src[c];
    acc += v * v;
  }
  sdata[tid] = acc;
  VL_SYNC();
  for (int o = PG_THREADS / 2; o > 0; o >>= 1) {
    if (tid < o) sdata[tid] += sdata[tid + o];
    VL_SYNC();
  }
  const float inv = pg_rsqrt(sdata[0] / (float)kv_lora + eps);
  for (int c = tid; c < kv_lora; c += PG_THREADS) {
    dst[c] = pg_f2h(src[c] * inv * kv_norm_w[c]);
  }
  const int half_r = rope / 2;
  for (int j = tid; j < half_r; j += PG_THREADS) {
    float cs, sn;
    pg_mla_yarn_cs(j, pos, rope, freq_base, freq_scale, ext_factor, attn_factor, corr0, corr1, cs, sn);
    const float x0 = src[kv_lora + 2 * j];
    const float x1 = src[kv_lora + 2 * j + 1];
    dst[kv_lora + 2 * j]     = pg_f2h(x0 * cs - x1 * sn);
    dst[kv_lora + 2 * j + 1] = pg_f2h(x0 * sn + x1 * cs);
  }
}

// Paged MLA stage 2: split q [T, nh, nope + rope] into head-major qn [nh, T, nope]
// and YaRN-roped qpe [T, nh, rope] at per-token positions[t]. Grid (nh, T), block 128.
extern "C" __global__ void __launch_bounds__(128)
vira_cu_paged_mla_q_split_f32(const float *__restrict__ q, float *__restrict__ qn,
                              float *__restrict__ qpe, const int *__restrict__ positions,
                              int T, int nh, int nope, int rope,
                              float freq_base, float freq_scale, float ext_factor,
                              float attn_factor, float corr0, float corr1) {
  const int tid = (int)threadIdx.x;
  const int h = (int)blockIdx.x;
  const int t = (int)blockIdx.y;
  if (h >= nh || t >= T) return;
  const int pos = positions[t];
  const int qd = nope + rope;
  const float *qr = q + ((size_t)t * (size_t)nh + (size_t)h) * (size_t)qd;
  float *qnr = qn + ((size_t)h * (size_t)T + (size_t)t) * (size_t)nope;
  float *qper = qpe + ((size_t)t * (size_t)nh + (size_t)h) * (size_t)rope;

  for (int i = tid; i < nope; i += 128) qnr[i] = qr[i];
  const int half_r = rope / 2;
  for (int j = tid; j < half_r; j += 128) {
    float cs, sn;
    pg_mla_yarn_cs(j, pos, rope, freq_base, freq_scale, ext_factor, attn_factor, corr0, corr1, cs, sn);
    const float x0 = qr[nope + 2 * j];
    const float x1 = qr[nope + 2 * j + 1];
    qper[2 * j]     = x0 * cs - x1 * sn;
    qper[2 * j + 1] = x0 * sn + x1 * cs;
  }
}

// Paged MLA stage 4: absorbed online-softmax attention over FP16 paged `cache_pool`
// [num_blocks * page_size, kv_lora + rope].
//   qa:           [nh, T, kv_lora] (float32)
//   qpe:          [T, nh, rope]    (float32)
//   ctx_out:      [nh, T, kv_lora] (float32)
//   mask:         optional [T, mask_stride] additive mask (< -1e20f = masked out)
// Requires kv_lora <= 1024, rope <= 256. Grid (nh, T), block 256 (8 warps).
extern "C" __global__ void __launch_bounds__(PG_THREADS)
vira_cu_paged_mla_attn_f16(const float *__restrict__ qa, const float *__restrict__ qpe,
                           const unsigned short *__restrict__ cache_pool,
                           const int *__restrict__ q_seq_id, const int *__restrict__ q_max_kv,
                           const int *__restrict__ block_tables,
                           const float *__restrict__ mask, int has_mask, int mask_stride,
                           float *__restrict__ ctx_out, int T, int nh, int kv_lora, int rope,
                           int max_blocks, int page_size, float scale) {
  __shared__ float sqa[1024];
  __shared__ float sqpe[256];
  __shared__ float sscores[PG_WARPS];

  const int tid = (int)threadIdx.x;
  const int wp = tid / PG_WARP;
  const int lane = tid & (PG_WARP - 1);
  const int h = (int)blockIdx.x;
  const int t = (int)blockIdx.y;
  if (h >= nh || t >= T) return;

  const int hm = h * T + t;
  const int stride = kv_lora + rope;
  const int seq_b = q_seq_id[t];
  const int n_keys = q_max_kv[t];
  const int *bt = block_tables + (size_t)seq_b * (size_t)max_blocks;

  const float *qar = qa + (size_t)hm * (size_t)kv_lora;
  const float *qper = qpe + ((size_t)t * (size_t)nh + (size_t)h) * (size_t)rope;
  for (int c = tid; c < kv_lora; c += PG_THREADS) sqa[c] = qar[c];
  for (int c = tid; c < rope; c += PG_THREADS) sqpe[c] = qper[c];
  VL_SYNC();

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  float m_val = -1e30f;
  float l_val = 0.0f;

  for (int k0 = 0; k0 < n_keys; k0 += PG_WARPS) {
    const int k = k0 + wp;
    float sc = -1e30f;
    if (k < n_keys) {
      bool masked = (has_mask && mask != nullptr && mask[(size_t)t * (size_t)mask_stride + (size_t)k] < -1e20f);
      if (!masked) {
        const int phys_blk = bt[k / page_size];
        const int blk_off = k % page_size;
        const size_t phys_row = (size_t)phys_blk * (size_t)page_size + (size_t)blk_off;
        const unsigned short *cr = cache_pool + phys_row * (size_t)stride;
        float dot = 0.0f;
        for (int c = lane; c < kv_lora; c += PG_WARP) dot += sqa[c] * pg_h2f(cr[c]);
        for (int c = lane; c < rope; c += PG_WARP) dot += sqpe[c] * pg_h2f(cr[kv_lora + c]);
        sc = pg_wsum(dot) * scale;
      }
    }
    if (lane == 0) sscores[wp] = sc;
    VL_SYNC();

    const int kn = (n_keys - k0) < PG_WARPS ? (n_keys - k0) : PG_WARPS;
    float bmax = m_val;
    for (int j = 0; j < kn; j++) {
      if (sscores[j] > bmax) bmax = sscores[j];
    }
    const float rescale = (l_val > 0.0f) ? expf(m_val - bmax) : 0.0f;
    acc0 *= rescale;
    acc1 *= rescale;
    acc2 *= rescale;
    acc3 *= rescale;
    l_val *= rescale;
    m_val = bmax;

    for (int j = 0; j < kn; j++) {
      const float sj = sscores[j];
      if (sj <= -1e29f) continue;
      const float wj = expf(sj - m_val);
      l_val += wj;
      const int k_j = k0 + j;
      const int phys_blk = bt[k_j / page_size];
      const int blk_off = k_j % page_size;
      const size_t phys_row = (size_t)phys_blk * (size_t)page_size + (size_t)blk_off;
      const unsigned short *cr = cache_pool + phys_row * (size_t)stride;
      const int c0 = tid;
      const int c1 = tid + 256;
      const int c2 = tid + 512;
      const int c3 = tid + 768;
      if (c0 < kv_lora) acc0 += wj * pg_h2f(cr[c0]);
      if (c1 < kv_lora) acc1 += wj * pg_h2f(cr[c1]);
      if (c2 < kv_lora) acc2 += wj * pg_h2f(cr[c2]);
      if (c3 < kv_lora) acc3 += wj * pg_h2f(cr[c3]);
    }
    VL_SYNC();
  }

  const float inv_l = l_val > 0.0f ? (1.0f / l_val) : 0.0f;
  float *co = ctx_out + (size_t)hm * (size_t)kv_lora;
  if (tid < kv_lora) co[tid] = acc0 * inv_l;
  if (tid + 256 < kv_lora) co[tid + 256] = acc1 * inv_l;
  if (tid + 512 < kv_lora) co[tid + 512] = acc2 * inv_l;
  if (tid + 768 < kv_lora) co[tid + 768] = acc3 * inv_l;
}
