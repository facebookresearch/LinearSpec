# Copyright (c) Meta Platforms, Inc. and affiliates.

"""The GDN head loop (``fast_markov_smem.FastMarkovSmemLoop``'s 15 steps) for B
requests at once, as per-step kernels in one CUDA graph.

Per step j (1..15), five main-stream launches:

1. ``tokproj``: ``ptok[b] = w_tok @ emb[prev_b]`` for every request (one warp per
   row, four requests at a time: the lane's 8 products, then four independent
   butterfly sums);
2. ``head``: grid (value head, request), 512 threads: the head block of the smem
   kernel verbatim (inputs, q/k norms, gated delta update of the 128 x 128 state,
   read, RMS norm, ``w_out`` partial), with the fp32 state kept in place between
   steps (``scratch``, read from SGLang's mamba pool at step 1);
3. ``rvec``: ``r[b] = bf16(sum over heads of the partials)`` (sequential over the 32
   heads, as the smem kernel's reduce-scatter), then ``r * rup`` in fp16 in the mma
   B-fragment order;
4. ``score``: the FP8 ``W_sub`` tiles against up to 8 requests per
   ``mma.m16n8k16`` (request = B column; per column the instruction sequence of the
   smem kernel), the bias / score / key epilogue, each block's best key per
   request;
5. ``pick``: per request the maximum of the blocks' keys and the slot's best
   outside-subset key -> the next token.

The step kernels preserve the persistent loop's per-token reduction order.
The hidden and gate projections, like the lift, use stacked GEMMs whose
rounding can differ from independent calls. The FP8 image, scales and ids
are permuted together into token-id order for a coalesced subset gather.

The bigram pointer shares the batch-one ``FastMarkovSmemPtrLoop`` weights,
history and paged values. Two additional launches run on a
side stream joined before launch 3 (overlapping launches 1-2): ``ptr_scan``
(16 chunks per request of [1, T + j - 1), each block's two latest bigram matches)
and ``ptr_gemv`` (merge, successor, match extension, slot features, the RMS-normed
layer-31 V row; the value-read and gate-successor GEMV rows, one warp per row and
up to 8 requests per weight load). Launch 3 adds the gate from r and those parts,
r' = bf16(r + g * read) and the successor's boost; launches 4-5 add the boost to
the successor's score inside or outside the subset. The gate's hidden part
(``ghid``) is one GEMM per draft, as ``phid``. The side stream is created on the
first call, which must not be under graph capture (warm up first).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import torch
from torch import Tensor

from .fast_markov import BLOCK, STEPS
from .fast_markov_smem import fragment_image, quantize_fp8_rows
from .hardware import cuda_flags, current_arch, fused_arch
from .sglang_gdnb_kernels import head_prep_sorted

PNCH = 16  # pointer lookup chunks per request (the kernel's PNCH)

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <climits>
#include <cstdint>

#define NT 512
#define NWARP 16
#define RR 256
#define DK 128
#define DV 128
#define HV 32
#define RATIO 2
#define KEYD 2048
#define PROWS 8256

__device__ __forceinline__ float bfr(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}
__device__ __forceinline__ float2 bfr2(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  const unsigned u = *reinterpret_cast<unsigned*>(&h);
  return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xFFFF0000u));
}
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
  return x;
}
__device__ __forceinline__ long long warp_max64(long long x) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    long long y = __shfl_xor_sync(0xffffffffu, x, o);
    x = y > x ? y : x;
  }
  return x;
}
__device__ __forceinline__ void unpack_bf8(const uint4& w, float* f) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&w);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 t = __bfloat1622float2(h[i]);
    f[2 * i] = t.x;
    f[2 * i + 1] = t.y;
  }
}
__device__ __forceinline__ unsigned e4m3_lo(unsigned x) {
  return ((x << 8) & 0x80008000u) | ((x << 7) & 0x3F803F80u);
}
__device__ __forceinline__ unsigned e4m3_hi(unsigned x) {
  return (x & 0x80008000u) | ((x >> 1) & 0x3F803F80u);
}
__device__ __forceinline__ void mma_f16(float* c, unsigned a0, unsigned a1, unsigned a2,
                                        unsigned a3, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
      "{%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// make_key of the smem kernel with tag 0 (keys of one step share the tag there)
__device__ __forceinline__ long long make_key(float sc, int id) {
  int bits = __float_as_int(sc);
  bits ^= ((bits >> 31) & 0x7FFFFFFF);
  const unsigned long long hi = (unsigned long long)(unsigned)bits << 32;
  const unsigned lo = (unsigned)(0xFFFFFF - id);
  return (long long)(hi | lo);
}
__device__ __forceinline__ int key_id(long long k) {
  return 0xFFFFFF - (int)(k & 0xFFFFFF);
}

// ---------------------------------------------------------------- Bigram pointer (fast_markov_ptr's
// stages per request; every expression as there, so a request's gate and drafts are its batch-1 ones)
#define PNCH 16    // lookup chunks per request
#define PGROWS 128
#define PVROWS 256
#define PKV 1024
#define PWS 1296
#define PWV 1280
struct PtrArgs {
  const int* hist;            // token history [rows, hw] (int32)
  const long long* ridx;      // [B] request rows
  const int* tlen;            // [B] T
  const int* r2t;             // req_to_token [rows, r2tw]
  const __nv_bfloat16* vbuf;  // the pointer layer's V pool [slots, 4, 256]
  const __nv_bfloat16* wbias; // the head's bias table [V, 256]
  const __nv_bfloat16* wsucc; // gate_in: features | pad | embedding | KV value columns [128, 1296]
  const __nv_bfloat16* wlow;  // gate_in: rank-vector columns [128, 256]
  const __nv_bfloat16* whl;   // gate_in: head-logit column [128]
  const float* ghid;          // [B][16][128]: gate_in bias + hidden columns . hidden_j
  const __nv_bfloat16* wgo;   // gate_out [128]
  const __nv_bfloat16* wval;  // value [256, 1280]
  unsigned long long* lk;     // [B][PNCH] lookup words {q1 32 | q2 32}
  int* info;                  // [B][2] found, successor
  float* rd;                  // [B][256] value read (bf16 values)
  float* gs;                  // [B][128] gate successor part
  int* psucc;                 // [B] boosted successor (-1: none)
  float* boost;               // [B] g * softplus(scale)
  float* fires;               // [B][16] g per step
  const unsigned char* inside;   // [V] subset membership
  const unsigned short* logits;  // [16 B, lstride] bf16
  const long long* anchor;    // [B]
  const long long* tokens;    // [B][15] drafts
  long long lstride;
  int hw, r2tw;
  int rpr;  // logits rows per request (slot j at row b * rpr + j)
  float bgo, boostk;
};
// z[pos] of request b: the history below T, the anchor at T, the drafts after T.
__device__ __forceinline__ int pzat(const PtrArgs& a, const int* zrow, int b, int T, int pos) {
  if (pos < T) return __ldg(zrow + pos);
  if (pos == T) return (int)a.anchor[b];
  return (int)a.tokens[(size_t)b * 15 + pos - T - 1];
}
// The two largest of (a1 > a2) over a warp; positions are distinct (or 0 = none).
__device__ __forceinline__ void warp_top2(int& a1, int& a2) {
  int m1 = a1;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m1 = max(m1, __shfl_xor_sync(0xffffffffu, m1, o));
  int c = a1 == m1 ? a2 : a1;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) c = max(c, __shfl_xor_sync(0xffffffffu, c, o));
  a1 = m1;
  a2 = c;
}

// P1. lookup: block (c, b) scans chunk c of [1, p) (p = T + j - 1) for the bigram (z[p - 1], z[p]),
// latest first, and publishes its two latest matches.
__global__ void __launch_bounds__(NT) ptr_scan_kernel(int j, const long long* __restrict__ prev, PtrArgs a) {
  __shared__ int scr[2 * NWARP];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int c = blockIdx.x, b = blockIdx.y;
  const int T = a.tlen[b];
  const int pp = T + j - 1;
  int q1 = 0, q2 = 0;
  if (pp >= 1) {  // T >= 1 for real requests; T = 0 only in warm-up / capture
    const int* zrow = a.hist + a.ridx[b] * (long long)a.hw;
    const int za = pzat(a, zrow, b, T, pp - 1), zb = (int)prev[b];
    const int cs = (pp - 1 + PNCH - 1) / PNCH;
    const int lo = 1 + c * cs, hi = min(pp, lo + cs);
    for (int pos = hi - 1 - tid; pos >= lo; pos -= NT) {
      if (pzat(a, zrow, b, T, pos) == zb && pzat(a, zrow, b, T, pos - 1) == za) {
        if (q1 == 0) {
          q1 = pos;
        } else if (q2 == 0) {
          q2 = pos;
          break;
        }
      }
    }
  }
  warp_top2(q1, q2);
  if (lane == 0) {
    scr[2 * warp] = q1;
    scr[2 * warp + 1] = q2;
  }
  __syncthreads();
  if (warp == 0) {
    int a1 = lane < NWARP ? scr[2 * lane] : 0, a2 = lane < NWARP ? scr[2 * lane + 1] : 0;
    warp_top2(a1, a2);
    if (lane == 0)
      a.lk[(size_t)b * PNCH + c] = ((unsigned long long)(unsigned)a1 << 32) | (unsigned long long)(unsigned)a2;
  }
}

// P2. per request (warps 0-7 of each block, 8 requests per blockIdx.y): the latest match q and the one
// before, successor, match extension, slot features, the successor's embedding and RMS-normed V row;
// then the successor-only GEMV rows (one warp per row: value read 256 rows, gate successor part 128).
__global__ void __launch_bounds__(NT) ptr_gemv_kernel(int j, int B, const __nv_bfloat16* __restrict__ emb,
                                                      PtrArgs a) {
  __shared__ __align__(16) float xS[8][PWV];  // emb[succ] (256) | normed V row (1024)
  __shared__ float fS[8][12];
  __shared__ int iS[8];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int gq = blockIdx.y;
  if (warp < 8) {
    const int b = gq * 8 + warp;
    int found = 0;
    if (b < B) {
      const int T = a.tlen[b];
      const int pp = T + j - 1;
      const int* zrow = a.hist + a.ridx[b] * (long long)a.hw;
      int m1 = 0, m2 = 0;
      if (lane < PNCH) {
        const unsigned long long x = a.lk[(size_t)b * PNCH + lane];
        m1 = (int)(x >> 32);
        m2 = (int)(x & 0xFFFFFFFFull);
      }
      warp_top2(m1, m2);
      const int q = m1, qq = m2;
      found = (q >= 1 && pp >= 1) ? 1 : 0;
      const int qc = max(q, 1);
      const int sp = found ? qc + 1 : 0;
      // extension: lane i (1..6) tests z[qc - 1 - i] == z[pp - 1 - i]; extra = leading run of passes
      int cond = 0;
      if (found && lane >= 1 && lane <= 6) {
        const int aa = qc - 1 - lane, cc = pp - 1 - lane;
        cond = (aa >= 0 && cc >= 0 && pzat(a, zrow, b, T, aa) == pzat(a, zrow, b, T, cc)) ? 1 : 0;
      }
      const unsigned bal = __ballot_sync(0xffffffffu, cond);
      const int extra = __ffs(~((bal >> 1) & 0x3Fu)) - 1;
      int zs = 0, zq = -1;
      if (found && lane == 7) zs = pzat(a, zrow, b, T, sp);
      if (found && qq >= 1 && lane == 8) zq = pzat(a, zrow, b, T, qq + 1);
      const int succ = found ? __shfl_sync(0xffffffffu, zs, 7) : 0;
      zq = __shfl_sync(0xffffffffu, zq, 8);
      const int has_prev = found && qq >= 1;
      const int agrees = has_prev && zq == succ;
      const int in_ctx = found && sp < T;
      if (lane == 0) {
        const int length = 2 + extra;
        const float f = (float)found;
        const float base_s = __uint_as_float((unsigned)a.logits[(size_t)(b * a.rpr + j) * a.lstride + succ] << 16);
        float* fe = fS[warp];
        fe[0] = f;
        fe[1] = bfr(f * (log1pf((float)max(pp - qc, 0)) / 11.090354888959125f));
        fe[2] = f * (float)(length == 2);
        fe[3] = f * (float)(length == 3);
        fe[4] = f * (float)(length == 4);
        fe[5] = f * (float)(length >= 5);
        fe[6] = f * (float)in_ctx;
        fe[7] = f * (float)has_prev;
        fe[8] = f * (float)agrees;
        fe[9] = bfr(f * ((float)j / 15.f));
        fe[10] = bfr(base_s * f / 16.f);
        if (blockIdx.x == 0) {
          a.info[2 * b] = found;
          a.info[2 * b + 1] = succ;
        }
      }
      if (found) {
        float* xr = xS[warp];
        float e8[8], v32[32];
        unpack_bf8(__ldg(reinterpret_cast<const uint4*>(emb + (size_t)succ * RR) + lane), e8);
#pragma unroll
        for (int i = 0; i < 8; ++i) xr[8 * lane + i] = e8[i];
        if (in_ctx) {
          const int loc = __ldg(a.r2t + a.ridx[b] * (long long)a.r2tw + sp);
          const uint4* vp = reinterpret_cast<const uint4*>(a.vbuf + (size_t)loc * PKV) + lane * 4;
#pragma unroll
          for (int k = 0; k < 4; ++k) unpack_bf8(__ldg(vp + k), v32 + 8 * k);
        } else {
#pragma unroll
          for (int k = 0; k < 32; ++k) v32[k] = 0.f;
        }
        float ss = 0.f;
#pragma unroll
        for (int k = 0; k < 32; ++k) ss += v32[k] * v32[k];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        const float vs = rsqrtf(ss / 256.f + 1e-6f);
#pragma unroll
        for (int k = 0; k < 32; ++k) xr[256 + 32 * lane + k] = bfr(v32[k] * vs);
      }
    }
    if (lane == 0) iS[warp] = found;
  }
  __syncthreads();
  const int gw = blockIdx.x * NWARP + warp;
  if (gw >= PVROWS + PGROWS) return;
  const bool is_val = gw < PVROWS;
  const __nv_bfloat16* wr = is_val ? a.wval + (size_t)gw * PWV : a.wsucc + (size_t)(gw - PVROWS) * PWS;
  const int eoff = is_val ? 0 : 16, voff = is_val ? 256 : 272;
  float wf = 0.f, we[8], wv[32];
  if (!is_val && lane < 11) wf = __bfloat162float(wr[lane]);
  unpack_bf8(__ldg(reinterpret_cast<const uint4*>(wr + eoff) + lane), we);
  {
    const uint4* wvp = reinterpret_cast<const uint4*>(wr + voff) + lane * 4;
#pragma unroll
    for (int k = 0; k < 4; ++k) unpack_bf8(__ldg(wvp + k), wv + 8 * k);
  }
  for (int r = 0; r < 8; ++r) {
    if (!iS[r]) continue;
    const int b = gq * 8 + r;
    const float* xr = xS[r];
    float acc = 0.f;
    if (!is_val && lane < 11) acc += wf * fS[r][lane];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc += we[i] * xr[8 * lane + i];
#pragma unroll
    for (int k = 0; k < 32; ++k) acc += wv[k] * xr[256 + 32 * lane + k];
    acc = warp_sum(acc);
    if (lane == 0) {
      if (is_val)
        a.rd[(size_t)b * PVROWS + gw] = bfr(acc);
      else
        a.gs[(size_t)b * PGROWS + gw - PVROWS] = acc;
    }
  }
}

// 1. token projection: ptok[b, row] = w_tok[row] . emb[prev_b] (fp32). Block: NT threads,
// ROWS rows; embedding rows of all requests staged in shared memory (bf16, 512 B each).
__global__ void __launch_bounds__(NT) tokproj_kernel(const long long* __restrict__ prev,
                                                     int B, const __nv_bfloat16* __restrict__ emb,
                                                     const __nv_bfloat16* __restrict__ w_tok,
                                                     float* __restrict__ ptok, int rows_per_block) {
  extern __shared__ __align__(16) unsigned char smem[];
  uint4* embS = reinterpret_cast<uint4*>(smem);  // [B][32] uint4
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  for (int i = tid; i < B * 32; i += NT) {
    const int b = i >> 5, l = i & 31;
    embS[i] = __ldg(reinterpret_cast<const uint4*>(emb + prev[b] * RR) + l);
  }
  __syncthreads();
  const int r0 = blockIdx.x * rows_per_block;
  const int r1 = min(PROWS, r0 + rows_per_block);
  for (int row = r0 + warp; row < r1; row += NWARP) {
    float w[8];
    unpack_bf8(__ldg(reinterpret_cast<const uint4*>(w_tok + (size_t)row * RR) + lane), w);
    int b = 0;
    // four requests at a time: independent butterfly chains (each value's sum order unchanged)
    for (; b + 4 <= B; b += 4) {
      float acc[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        float e[8];
        unpack_bf8(embS[(b + u) * 32 + lane], e);
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) a += w[i] * e[i];
        acc[u] = a;
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
        for (int u = 0; u < 4; ++u) acc[u] += __shfl_xor_sync(0xffffffffu, acc[u], o);
      }
      if (lane == 0) {
#pragma unroll
        for (int u = 0; u < 4; ++u) ptok[(size_t)(b + u) * PROWS + row] = acc[u];
      }
    }
    for (; b < B; ++b) {
      float e[8];
      unpack_bf8(embS[b * 32 + lane], e);
      float acc = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) acc += w[i] * e[i];
      acc = warp_sum(acc);
      if (lane == 0) ptok[(size_t)b * PROWS + row] = acc;
    }
  }
}

// 2. one head of one request (the smem kernel's head block). State in place: step 1 reads
// SGLang's pool slot ([HV, V, K] fp32), later steps the scratch ([B][HV][8][NT] float4).
__global__ void __launch_bounds__(NT, 1) head_kernel(
    int j, const float* __restrict__ pool, long long slot_stride, const long long* __restrict__ midx,
    float4* __restrict__ scratch, const float* __restrict__ ptok, const float* __restrict__ phid,
    const float* __restrict__ a_log_p, const float* __restrict__ dt_bias_p,
    const __nv_bfloat16* __restrict__ w_out, float* __restrict__ part, float eps, float qscale) {
  __shared__ __align__(16) float hq[128];
  __shared__ __align__(16) float hk[128];
  __shared__ __align__(16) float hv[128];
  __shared__ __align__(16) float ho[128];
  __shared__ __align__(16) float red[64];
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = tid >> 5;
  const int h = blockIdx.x, b = blockIdx.y;
  const int hrow = tid >> 2, qd = tid & 3;
  float S[32];
  float4* sc = scratch + (size_t)(b * HV + h) * 8 * NT + tid;
  if (j == 1) {
    const float* src = pool + (size_t)midx[b] * slot_stride + (size_t)h * DV * DK + (size_t)hrow * DK;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      const float4 x = *reinterpret_cast<const float4*>(src + 16 * m + 4 * qd);
      S[4 * m] = x.x;
      S[4 * m + 1] = x.y;
      S[4 * m + 2] = x.z;
      S[4 * m + 3] = x.w;
    }
  } else {
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      const float4 x = sc[m * NT];
      S[4 * m] = x.x;
      S[4 * m + 1] = x.y;
      S[4 * m + 2] = x.z;
      S[4 * m + 3] = x.w;
    }
  }
  const float a_log = a_log_p[h], dt_b = dt_bias_p[h];
  {
    const int kh = h / RATIO;
    const float* prow = phid + ((size_t)b * 16 + j) * PROWS;
    const float* trow = ptok + (size_t)b * PROWS;
    int row = -1;
    float* dst = nullptr;
    if (tid < 128) {
      row = kh * DK + tid;
      dst = hq + tid;
    } else if (tid < 256) {
      row = KEYD + kh * DK + tid - 128;
      dst = hk + tid - 128;
    } else if (tid < 384) {
      row = 2 * KEYD + h * DV + tid - 256;
      dst = hv + tid - 256;
    } else if (tid < 386) {
      row = 2 * KEYD + HV * DV + (tid - 384) * HV + h;
      dst = red + 40 + tid - 384;
    }
    if (row >= 0) {
      const float ph = prow[row];
      const float x = bfr(trow[row] + ph);
      if (tid == 384) {
        *dst = bfr(__frcp_rn(1.f + __expf(-x)));  // beta
      } else if (tid == 385) {
        const float dsum = bfr(x + dt_b);
        const float sp = dsum > 20.f ? dsum : log1pf(__expf(dsum));
        *dst = __expf(-__expf(a_log) * sp);  // decay
      } else {
        *dst = x;
      }
    }
  }
  __syncthreads();
  float sq, sk;
  {
    const float4 q4 = reinterpret_cast<const float4*>(hq)[lane];
    const float4 k4 = reinterpret_cast<const float4*>(hk)[lane];
    sq = warp_sum((bfr(q4.x * q4.x) + bfr(q4.y * q4.y)) + (bfr(q4.z * q4.z) + bfr(q4.w * q4.w)));
    sk = warp_sum((bfr(k4.x * k4.x) + bfr(k4.y * k4.y)) + (bfr(k4.z * k4.z) + bfr(k4.w * k4.w)));
  }
  const float beta = red[40], decay = red[41];
  __syncthreads();
  if (tid < 128)
    hq[tid] = bfr(hq[tid] * rsqrtf(sq + 1e-6f) * qscale);
  else if (tid < 256)
    hk[tid - 128] = bfr(hk[tid - 128] * rsqrtf(sk + 1e-6f));
  __syncthreads();
  float dot = 0.f;
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    const float4 k4 = *reinterpret_cast<const float4*>(hk + 16 * m + 4 * qd);
    S[4 * m] *= decay;
    S[4 * m + 1] *= decay;
    S[4 * m + 2] *= decay;
    S[4 * m + 3] *= decay;
    const float2 s01 = bfr2(S[4 * m], S[4 * m + 1]);
    const float2 s23 = bfr2(S[4 * m + 2], S[4 * m + 3]);
    dot += s01.x * k4.x;
    dot += s01.y * k4.y;
    dot += s23.x * k4.z;
    dot += s23.y * k4.w;
  }
  dot += __shfl_xor_sync(0xffffffffu, dot, 1);
  dot += __shfl_xor_sync(0xffffffffu, dot, 2);
  const float u = bfr(beta * (hv[hrow] - bfr(dot)));
  float dot2 = 0.f;
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    const float4 k4 = *reinterpret_cast<const float4*>(hk + 16 * m + 4 * qd);
    const float4 q4 = *reinterpret_cast<const float4*>(hq + 16 * m + 4 * qd);
    const float2 d01 = bfr2(u * k4.x, u * k4.y);
    const float2 d23 = bfr2(u * k4.z, u * k4.w);
    S[4 * m] += d01.x;
    S[4 * m + 1] += d01.y;
    S[4 * m + 2] += d23.x;
    S[4 * m + 3] += d23.y;
    const float2 s01 = bfr2(S[4 * m], S[4 * m + 1]);
    const float2 s23 = bfr2(S[4 * m + 2], S[4 * m + 3]);
    dot2 += s01.x * q4.x;
    dot2 += s01.y * q4.y;
    dot2 += s23.x * q4.z;
    dot2 += s23.y * q4.w;
  }
  dot2 += __shfl_xor_sync(0xffffffffu, dot2, 1);
  dot2 += __shfl_xor_sync(0xffffffffu, dot2, 2);
  if (qd == 0) ho[hrow] = bfr(dot2);
#pragma unroll
  for (int m = 0; m < 8; ++m) sc[m * NT] = make_float4(S[4 * m], S[4 * m + 1], S[4 * m + 2], S[4 * m + 3]);
  __syncthreads();
  if (warp < 4) {
    const float4 o4 = reinterpret_cast<const float4*>(ho)[lane];
    const float ss = warp_sum((o4.x * o4.x + o4.y * o4.y) + (o4.z * o4.z + o4.w * o4.w));
    const float scl = rsqrtf(ss / DV + eps);
    hv[tid] = bfr(ho[tid] * scl);
  }
  __syncthreads();
  {
    const int oo = tid >> 1, hf = tid & 1;
    float acc = 0.f;
#pragma unroll 2
    for (int k = 0; k < 8; ++k) {
      float w[8];
      const uint4 w4 = __ldg(reinterpret_cast<const uint4*>(w_out) + (size_t)h * 4096 + k * NT + tid);
      unpack_bf8(w4, w);
      const float4 n0 = *reinterpret_cast<const float4*>(hv + hf * 64 + 8 * k);
      const float4 n1 = *reinterpret_cast<const float4*>(hv + hf * 64 + 8 * k + 4);
      acc += w[0] * n0.x;
      acc += w[1] * n0.y;
      acc += w[2] * n0.z;
      acc += w[3] * n0.w;
      acc += w[4] * n1.x;
      acc += w[5] * n1.y;
      acc += w[6] * n1.z;
      acc += w[7] * n1.w;
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (hf == 0) part[((size_t)b * HV + h) * RR + oo] = acc;
  }
}

// 3. r[b] = bf16(sum_hh part[b, hh]) and its fp16 mma B-fragment image (r * rup). The pointer
// gate from r (r columns, head-logit column r . w_bias[succ]) and the published parts, then
// r' = bf16(r + g * read) and the successor's boost.
__global__ void __launch_bounds__(RR) rvec_kernel(int j, const float* __restrict__ part,
                                                  unsigned short* __restrict__ rfrag,
                                                  float rup, PtrArgs a) {
  const int b = blockIdx.x, tid = threadIdx.x;  // 256 threads
  float s = 0.f;
#pragma unroll
  for (int hh = 0; hh < HV; ++hh) s += part[((size_t)b * HV + hh) * RR + tid];
  float rv = bfr(s);
  {
    __shared__ __align__(16) float rsm[RR];
    __shared__ float pre[PGROWS];
    __shared__ float gsh[2];
    const int lane = tid & 31, warp = tid >> 5;
    const int found = a.info[2 * b], succ = a.info[2 * b + 1];
    float gval = 0.f;
    if (found) {
      rsm[tid] = rv;
      __syncthreads();
      float r8[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) r8[i] = rsm[8 * lane + i];
#pragma unroll 4
      for (int k = 0; k < 16; ++k) {
        const int c = warp * 16 + k;
        float w8[8];
        unpack_bf8(__ldg(reinterpret_cast<const uint4*>(a.wlow + (size_t)c * RR) + lane), w8);
        float x = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) x += w8[i] * r8[i];
        x = warp_sum(x);
        if (lane == 0) pre[c] = x;
      }
      if (warp == 0) {
        float w8[8];
        unpack_bf8(__ldg(reinterpret_cast<const uint4*>(a.wbias + (size_t)succ * RR) + lane), w8);
        float x = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) x += r8[i] * w8[i];
        x = warp_sum(x);
        if (lane == 0) gsh[0] = bfr(x / 16.f);
      }
      __syncthreads();
      if (tid < PGROWS) {
        const float xhl = gsh[0];
        float zz = pre[tid] + a.ghid[((size_t)b * 16 + j) * PGROWS + tid] + a.gs[(size_t)b * PGROWS + tid] +
                   __bfloat162float(a.whl[tid]) * xhl;
        zz = bfr(zz);
        const float act = bfr(zz / (1.f + __expf(-zz)));
        pre[tid] = act * __bfloat162float(a.wgo[tid]);
      }
      __syncthreads();
      if (warp == 0) {
        float x = (pre[lane] + pre[lane + 32]) + (pre[lane + 64] + pre[lane + 96]);
        x = warp_sum(x);
        const float o = bfr(x + a.bgo);
        if (lane == 0) gsh[1] = 1.f / (1.f + __expf(-o));
      }
      __syncthreads();
      gval = gsh[1];
    }
    if (tid == 0) {
      a.psucc[b] = gval != 0.f ? succ : -1;
      a.boost[b] = gval * a.boostk;
      a.fires[(size_t)b * 16 + j] = gval;
    }
    if (gval != 0.f) rv = bfr(rv + gval * a.rd[(size_t)b * PVROWS + tid]);
  }
  rv *= rup;
  const int t4f = tid >> 6, sf = (tid >> 2) & 15, i = tid & 3;
  const __half x = __float2half_rn(rv);
  rfrag[(size_t)b * RR + ((sf * 4 + t4f) * 2 + (i & 1)) * 2 + (i >> 1)] =
      *reinterpret_cast<const unsigned short*>(&x);
}

// 4. scores of this block's tiles for every request (8 per mma), best key per request; G = the
// number of 8-request groups (compile time: registers and loops sized to the batch).
template <int G>
__global__ void __launch_bounds__(NT) score_kernel(
    int j, int B, int ntiles, const uint4* __restrict__ wimg, const float* __restrict__ rowmul,
    const int* __restrict__ sub_ids, const unsigned short* __restrict__ rfrag,
    const __nv_bfloat16* __restrict__ base, int N, long long* __restrict__ bkeys, float rdown,
    const int* __restrict__ psucc, const float* __restrict__ boost, int rpr) {
  __shared__ __align__(16) unsigned short rS[G * 8 * RR];  // [request][fragment image]
  __shared__ long long keyS[NWARP][G * 8];
  __shared__ int psS[G * 8];
  __shared__ float bsS[G * 8];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  for (int i = tid; i < B * RR; i += NT) rS[i] = rfrag[i];
  for (int i = tid; i < (G * 8 - B) * RR; i += NT) rS[B * RR + i] = 0;
  {
    if (tid < G * 8) {
      psS[tid] = tid < B ? psucc[tid] : -1;
      bsS[tid] = tid < B ? boost[tid] : 0.f;
    }
  }
  __syncthreads();
  const int t4 = lane & 3, g = lane >> 2;
  long long best[G][2];
#pragma unroll
  for (int q = 0; q < G; ++q) best[q][0] = best[q][1] = LLONG_MIN;
  const int per = (ntiles + gridDim.x - 1) / gridDim.x;
  const int t0 = blockIdx.x * per, t1 = min(ntiles, t0 + per);
  for (int tl = t0 + warp; tl < t1; tl += NWARP) {
    const uint4* wt = wimg + (size_t)tl * 256 + lane;
    uint4 x0[4], x1[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      x0[q] = __ldg(wt + q * 32);
      x1[q] = __ldg(wt + (4 + q) * 32);
    }
    const int lrow0 = tl * 16 + g, lrow1 = lrow0 + 8;
    const float rm0 = rowmul[lrow0], rm1 = rowmul[lrow1];
    const int id0 = sub_ids[lrow0], id1 = sub_ids[lrow1];
#pragma unroll
    for (int gq = 0; gq < G; ++gq) {
      {
        // column g of this group = request 8 gq + g; lane reads its column's fragments
        const uint2* bS = reinterpret_cast<const uint2*>(rS + (size_t)(gq * 8 + g) * RR) + t4;
        float c0[4] = {0.f, 0.f, 0.f, 0.f}, c1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const uint2 b0 = bS[(4 * q) * 4], b1 = bS[(4 * q + 1) * 4];
          const uint2 b2 = bS[(4 * q + 2) * 4], b3 = bS[(4 * q + 3) * 4];
          mma_f16(c0, e4m3_lo(x0[q].x), e4m3_lo(x1[q].x), e4m3_hi(x0[q].x), e4m3_hi(x1[q].x), b0.x, b0.y);
          mma_f16(c1, e4m3_lo(x0[q].y), e4m3_lo(x1[q].y), e4m3_hi(x0[q].y), e4m3_hi(x1[q].y), b1.x, b1.y);
          mma_f16(c0, e4m3_lo(x0[q].z), e4m3_lo(x1[q].z), e4m3_hi(x0[q].z), e4m3_hi(x1[q].z), b2.x, b2.y);
          mma_f16(c1, e4m3_lo(x0[q].w), e4m3_lo(x1[q].w), e4m3_hi(x0[q].w), e4m3_hi(x1[q].w), b3.x, b3.y);
        }
        // output (row g / g + 8, column 2 t4 / 2 t4 + 1)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int req = gq * 8 + 2 * t4 + e;
          if (req < B) {
            const __nv_bfloat16* bj = base + ((size_t)req * rpr + j) * N;
            const float acc0 = c0[e] + c1[e];
            const float bias0 = bfr(rm0 * (acc0 * rdown));
            float sc0 = bfr(__bfloat162float(bj[lrow0]) + bias0);
            const float acc1 = c0[2 + e] + c1[2 + e];
            const float bias1 = bfr(rm1 * (acc1 * rdown));
            float sc1 = bfr(__bfloat162float(bj[lrow1]) + bias1);
            if (id0 == psS[req]) sc0 += bsS[req];
            if (id1 == psS[req]) sc1 += bsS[req];
            const long long k0 = make_key(sc0, id0);
            const long long k1 = make_key(sc1, id1);
            long long kk = k0 > k1 ? k0 : k1;
            best[gq][e] = kk > best[gq][e] ? kk : best[gq][e];
          }
        }
      }
    }
  }
  // per column: the maximum over the warp's 8 lanes of that column (same t4), then warps
#pragma unroll
  for (int gq = 0; gq < G; ++gq) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      long long x = best[gq][e];
#pragma unroll
      for (int o = 4; o < 32; o <<= 1) {
        long long y = __shfl_xor_sync(0xffffffffu, x, o);
        x = y > x ? y : x;
      }
      if (g == 0) keyS[warp][gq * 8 + 2 * t4 + e] = x;
    }
  }
  __syncthreads();
  if (tid < B) {
    long long m = keyS[0][tid];
    for (int w = 1; w < NWARP; ++w) m = keyS[w][tid] > m ? keyS[w][tid] : m;
    bkeys[(size_t)tid * gridDim.x + blockIdx.x] = m;
  }
}

// 5. next token per request: max of the score blocks' keys and the slot's outside key (a boosted
// successor outside the subset keeps its logit plus the boost, as in the smem kernel's outside pass;
// the boost is >= 0, so the maximum with the unboosted outside maximum is the boosted set's maximum).
__global__ void pick_kernel(int j, int nblk, const long long* __restrict__ bkeys,
                            const long long* __restrict__ okey, long long* __restrict__ prev,
                            long long* __restrict__ tokens, int rpr, PtrArgs a) {
  const int b = blockIdx.x, lane = threadIdx.x;  // 32 threads
  long long m = LLONG_MIN;
  for (int i = lane; i < nblk; i += 32) {
    const long long k = bkeys[(size_t)b * nblk + i];
    m = k > m ? k : m;
  }
  m = warp_max64(m);
  if (lane == 0) {
    long long o = okey[(size_t)b * rpr + j];
    {
      const int ps = a.psucc[b];
      if (ps >= 0 && !a.inside[ps]) {
        float osc = __uint_as_float((unsigned)a.logits[(size_t)(b * rpr + j) * a.lstride + ps] << 16);
        osc += a.boost[b];
        const long long k = make_key(osc, ps);
        o = k > o ? k : o;
      }
    }
    m = o > m ? o : m;
    const long long t = key_id(m);
    prev[b] = t;
    tokens[(size_t)b * 15 + j - 1] = t;
  }
}

void loop(std::vector<int64_t> p, int64_t B, int64_t nscore, int64_t slot_stride,
          double eps, double qscale, double rup, std::vector<int64_t> pp,
          double bgo, double boostk) {
  constexpr int N = 65536, rpr = 16;
  // No polling across blocks here: stream dependencies order the kernels.
  // The score grid, key buffer stride and final reduction must agree exactly.
  int device = -1;
  cudaDeviceProp props{};
  C10_CUDA_CHECK(cudaGetDevice(&device));
  C10_CUDA_CHECK(cudaGetDeviceProperties(&props, device));
  TORCH_CHECK(props.major * 10 + props.minor == LS_ARCH && props.multiProcessorCount == LS_SMS &&
              nscore == props.multiProcessorCount && props.maxThreadsPerBlock >= NT,
              "batched head: incompatible device or score grid");
  TORCH_CHECK(B >= 2 && B <= 32, "batched head: invalid batch size");
  TORCH_CHECK(p.size() == 21 && pp.size() == 24, "batched head: pointer count");
  int i = 0;
  long long* prev = (long long*)p[i++];
  const long long* anchor = (const long long*)p[i++];
  const __nv_bfloat16* emb = (const __nv_bfloat16*)p[i++];
  const __nv_bfloat16* w_tok = (const __nv_bfloat16*)p[i++];
  float* ptok = (float*)p[i++];
  const float* pool = (const float*)p[i++];
  const long long* midx = (const long long*)p[i++];
  float4* scratch = (float4*)p[i++];
  const float* phid = (const float*)p[i++];
  const float* a_log = (const float*)p[i++];
  const float* dt_bias = (const float*)p[i++];
  const __nv_bfloat16* w_out = (const __nv_bfloat16*)p[i++];
  float* part = (float*)p[i++];
  unsigned short* rfrag = (unsigned short*)p[i++];
  const uint4* wimg = (const uint4*)p[i++];
  const float* rowmul = (const float*)p[i++];
  const int* sub_ids = (const int*)p[i++];
  const __nv_bfloat16* base = (const __nv_bfloat16*)p[i++];
  long long* bkeys = (long long*)p[i++];
  const long long* okey = (const long long*)p[i++];
  long long* tokens = (long long*)p[i++];
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  // Bigram pointer: lookup + successor GEMVs on a side stream (joined before the gate),
  // overlapping the token projection and the head update as in the smem kernel's non-head blocks.
  PtrArgs pa{};
  static const int side_device = device;
  TORCH_CHECK(device == side_device, "batched head: side stream belongs to another device");
  static cudaStream_t side = nullptr;
  static cudaEvent_t ev_m = nullptr, ev_s = nullptr;
  {
    int k = 0;
    pa.hist = (const int*)pp[k++];
    pa.ridx = (const long long*)pp[k++];
    pa.tlen = (const int*)pp[k++];
    pa.r2t = (const int*)pp[k++];
    pa.vbuf = (const __nv_bfloat16*)pp[k++];
    pa.wbias = (const __nv_bfloat16*)pp[k++];
    pa.wsucc = (const __nv_bfloat16*)pp[k++];
    pa.wlow = (const __nv_bfloat16*)pp[k++];
    pa.whl = (const __nv_bfloat16*)pp[k++];
    pa.ghid = (const float*)pp[k++];
    pa.wgo = (const __nv_bfloat16*)pp[k++];
    pa.wval = (const __nv_bfloat16*)pp[k++];
    pa.lk = (unsigned long long*)pp[k++];
    pa.info = (int*)pp[k++];
    pa.rd = (float*)pp[k++];
    pa.gs = (float*)pp[k++];
    pa.psucc = (int*)pp[k++];
    pa.boost = (float*)pp[k++];
    pa.fires = (float*)pp[k++];
    pa.inside = (const unsigned char*)pp[k++];
    pa.logits = (const unsigned short*)pp[k++];
    pa.lstride = (long long)pp[k++];
    pa.hw = (int)pp[k++];
    pa.r2tw = (int)pp[k++];
    pa.anchor = anchor;
    pa.tokens = tokens;
    pa.rpr = (int)rpr;
    pa.bgo = (float)bgo;
    pa.boostk = (float)boostk;
    if (side == nullptr) {  // first (eager) call: the stream and events exist before any capture
      C10_CUDA_CHECK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
      C10_CUDA_CHECK(cudaEventCreateWithFlags(&ev_m, cudaEventDisableTiming));
      C10_CUDA_CHECK(cudaEventCreateWithFlags(&ev_s, cudaEventDisableTiming));
    }
  }
  const int rows_per_block = 64;
  const int tblocks = (PROWS + rows_per_block - 1) / rows_per_block;
  const int tsmem = (int)B * 512;
  C10_CUDA_CHECK(cudaMemcpyAsync(prev, anchor, B * sizeof(long long), cudaMemcpyDeviceToDevice, stream));
  const float rdown = (float)(1.0 / rup);
  for (int j = 1; j <= 15; ++j) {
    C10_CUDA_CHECK(cudaEventRecord(ev_m, stream));
    C10_CUDA_CHECK(cudaStreamWaitEvent(side, ev_m, 0));
    ptr_scan_kernel<<<dim3(PNCH, (unsigned)B), NT, 0, side>>>(j, prev, pa);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    ptr_gemv_kernel<<<dim3((PVROWS + PGROWS) / NWARP, (unsigned)((B + 7) / 8)), NT, 0, side>>>(j, (int)B, emb, pa);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    C10_CUDA_CHECK(cudaEventRecord(ev_s, side));
    tokproj_kernel<<<tblocks, NT, tsmem, stream>>>(prev, (int)B, emb, w_tok, ptok, rows_per_block);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    head_kernel<<<dim3(HV, (unsigned)B), NT, 0, stream>>>(j, pool, slot_stride, midx, scratch, ptok, phid,
                                                         a_log, dt_bias, w_out, part, (float)eps, (float)qscale);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    C10_CUDA_CHECK(cudaStreamWaitEvent(stream, ev_s, 0));
    rvec_kernel<<<(unsigned)B, RR, 0, stream>>>(j, part, rfrag, (float)rup, pa);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    switch ((B + 7) >> 3) {
#define LS_SCORE(GG) \
  case GG: \
    score_kernel<GG><<<(unsigned)nscore, NT, 0, stream>>>(j, (int)B, N / 16, wimg, rowmul, sub_ids, \
        rfrag, base, N, bkeys, rdown, pa.psucc, pa.boost, rpr); \
    C10_CUDA_KERNEL_LAUNCH_CHECK(); \
    break;
      LS_SCORE(1) LS_SCORE(2) LS_SCORE(3) LS_SCORE(4)
#undef LS_SCORE
    }
    pick_kernel<<<(unsigned)B, 32, 0, stream>>>(j, (int)nscore, bkeys, okey, prev, tokens, rpr, pa);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}
"""

_CPP_SRC = r"""
#include <torch/extension.h>
void loop(std::vector<int64_t> p, int64_t B, int64_t nscore, int64_t slot_stride,
          double eps, double qscale, double rup, std::vector<int64_t> pp,
          double bgo, double boostk);
"""


def _module(device: torch.device | None = None) -> Any:
    return _build(current_arch(device))


@lru_cache(maxsize=2)
def _build(arch: int) -> Any:
    from torch.utils.cpp_extension import load_inline

    return load_inline(
        name=f"linear_spec_batched_ptr_sm{arch}_v2",
        cpp_sources=_CPP_SRC,
        cuda_sources=_CUDA_SRC,
        functions=["loop"],
        extra_cuda_cflags=cuda_flags(arch),
    )


class BatchedHeadLoop:
    """The batched head loop for up to ``max_b`` requests, built on a batch-1
    ``FastMarkovSmemLoop`` (``smem``): its head weights, FP8 ``W_sub`` image, row
    scales, subset and ``rup`` / ``qscale``. Call ``run`` inside the drafter's
    graph after the LM head: ``hidden [16 B, H]``, ``logits [16 B, V]``,
    ``anchor [B]``, the head's state layer of SGLang's pool and ``midx [B]``."""

    def __init__(self, smem: Any, max_b: int) -> None:
        w = smem.w
        dev = w.w_tok.device
        props = torch.cuda.get_device_properties(dev)
        fused_arch(props)
        if not 2 <= max_b <= 32 or (smem.fmt, smem.n, smem.vocab, smem.blocks) != (
            "fp8",
            65536,
            248320,
            props.multi_processor_count,
        ):
            raise ValueError(
                "Expected one block per SM and an FP8 pointer head with 65,536 bias rows"
            )
        if (
            w.rows,
            w.rank,
            w.num_k_heads,
            w.num_v_heads,
            w.head_k_dim,
            w.head_v_dim,
            smem.kv_heads,
        ) != (8256, 256, 16, 32, 128, 128, 4):
            raise ValueError("Expected the Qwen3.5-4B GDN pointer head")
        # The CUDA kernels dereference packed rows with vectorized loads.
        for weight, shape in (
            (w.emb, (248320, 256)),
            (w.w_bias, (248320, 256)),
            (w.w_tok, (8256, 256)),
            (w.w_hid, (8256, 2560)),
            (smem.w_out_img, (32, 8, 256, 2, 8)),
            (smem.wsucc, (128, 1296)),
            (smem.wlow, (128, 256)),
            (smem.whl, (128,)),
            (smem.whid, (128, 2560)),
            (smem.wval, (256, 1280)),
            (smem.wgo, (128,)),
        ):
            if (
                weight.shape != shape
                or weight.dtype != torch.bfloat16
                or weight.device != dev
                or not weight.is_contiguous()
                or weight.data_ptr() % 16
            ):
                raise ValueError(
                    f"Expected contiguous, aligned bf16 weights of shape {shape}"
                )
        self.smem, self.w, self.max_b = smem, w, max_b
        self.n = smem.n
        self.vocab = smem.vocab
        self.nscore = smem.blocks
        f32 = {"dtype": torch.float32, "device": dev}
        self.ptok = torch.empty(max_b, w.rows, **f32)
        self.phid = torch.empty(max_b, BLOCK, w.rows, **f32)
        self.scratch = torch.empty(max_b, w.num_v_heads, 8, 512, 4, **f32)
        self.part = torch.empty(max_b, w.num_v_heads, w.rank, **f32)
        self.rfrag = torch.empty(max_b, w.rank, dtype=torch.int16, device=dev)
        self.base = torch.empty(max_b, BLOCK, self.n, dtype=torch.bfloat16, device=dev)
        self.okey = torch.empty(max_b, BLOCK, dtype=torch.int64, device=dev)
        self.bkeys = torch.empty(max_b, self.nscore, dtype=torch.int64, device=dev)
        self.prev = torch.empty(max_b, dtype=torch.int64, device=dev)
        self.tokens = torch.zeros(max_b, STEPS, dtype=torch.int64, device=dev)
        # The subset in token-id order (W_sub rows, row scales and ids permuted alike; per-token
        # scores and keys are unchanged): the slots' subset logits are then written in one
        # coalesced pass over each logits row (head_prep_sorted).

        order = torch.argsort(smem.subset.long())
        self.sub_s = smem.subset.long()[order].to(torch.int32).contiguous()
        q, scale = quantize_fp8_rows(w.w_bias[self.sub_s.long()].contiguous())
        self.rowmul_s = (scale * 256.0).contiguous()
        if not torch.equal(self.rowmul_s, smem.rowmul[order]):
            raise RuntimeError("sorted W_sub row scales differ from the batch-1 loop's")
        self.img_s = fragment_image(q.view(torch.uint8), "fp8")
        inside = torch.zeros(self.vocab, dtype=torch.uint8, device=dev)
        inside[self.sub_s.long()] = 1
        self.inside = inside
        self.chunkv = 4096
        nchunk = (self.vocab + self.chunkv - 1) // self.chunkv
        counts = torch.bincount(self.sub_s.long() // self.chunkv, minlength=nchunk)
        self.prefix = (torch.cumsum(counts, 0) - counts).to(torch.int32).contiguous()
        i32 = {"dtype": torch.int32, "device": dev}
        self.ghid = torch.zeros(max_b, BLOCK, smem.whid.shape[0], **f32)
        self.p_lk = torch.zeros(max_b, PNCH, dtype=torch.int64, device=dev)
        self.p_info = torch.zeros(max_b, 2, **i32)
        self.p_rd = torch.zeros(max_b, smem.wval.shape[0], **f32)
        self.p_gs = torch.zeros(max_b, smem.whid.shape[0], **f32)
        self.p_succ = torch.full((max_b,), -1, **i32)
        self.p_boost = torch.zeros(max_b, **f32)
        self.fires = torch.zeros(max_b, BLOCK, **f32)

    def _projections(self, hidden: Tensor, b: int) -> None:
        torch.mm(
            hidden,
            self.w.w_hid.t(),
            out_dtype=torch.float32,
            out=self.phid[:b].view(b * BLOCK, -1),
        )
        torch.mm(
            hidden,
            self.smem.whid.t(),
            out_dtype=torch.float32,
            out=self.ghid[:b].view(b * BLOCK, -1),
        )
        self.ghid[:b].add_(self.smem.bg)

    def _pointer_args(self, logits: Tensor, tlen: Tensor, ridx: Tensor) -> list[int]:
        pl = self.smem
        return [
            pl.hist.data_ptr(),
            ridx.data_ptr(),
            tlen.data_ptr(),
            pl.r2t.data_ptr(),
            pl.vbuf.data_ptr(),
            self.w.w_bias.data_ptr(),
            pl.wsucc.data_ptr(),
            pl.wlow.data_ptr(),
            pl.whl.data_ptr(),
            self.ghid.data_ptr(),
            pl.wgo.data_ptr(),
            pl.wval.data_ptr(),
            self.p_lk.data_ptr(),
            self.p_info.data_ptr(),
            self.p_rd.data_ptr(),
            self.p_gs.data_ptr(),
            self.p_succ.data_ptr(),
            self.p_boost.data_ptr(),
            self.fires.data_ptr(),
            self.inside.data_ptr(),
            logits.data_ptr(),
            logits.stride(0),
            pl.hist.shape[1],
            pl.r2t.shape[1],
        ]

    def run(
        self,
        hidden: Tensor,
        logits: Tensor,
        anchor: Tensor,
        pool: Tensor,
        midx: Tensor,
        tlen: Tensor,
        ridx: Tensor,
    ) -> Tensor:
        """Return [B, 15] proposals. Inputs are the drafter's fixed graph buffers."""
        b = anchor.shape[0]
        if not 2 <= b <= self.max_b:
            raise ValueError("Invalid request count for batched GDN head")
        for tensor, shape, dtype in (
            (hidden, (b * BLOCK, 2560), torch.bfloat16),
            (logits, (b * BLOCK, self.vocab), torch.bfloat16),
            (anchor, (b,), torch.int64),
            (midx, (b,), torch.int64),
            (tlen, (b,), torch.int32),
            (ridx, (b,), torch.int64),
            (pool, (pool.shape[0], 32, 128, 128), torch.float32),
        ):
            if (
                tensor.shape != shape
                or tensor.dtype != dtype
                or not tensor.is_contiguous()
                or tensor.device != self.prev.device
            ):
                raise ValueError(
                    f"Invalid batched head input: expected contiguous {dtype} {shape}"
                )
        self._projections(hidden, b)
        head_prep_sorted(
            logits,
            self.inside,
            self.prefix,
            self.n,
            self.base[:b],
            self.okey[:b],
            chunkv=self.chunkv,
        )
        sm = self.smem
        ptrs = [
            self.prev.data_ptr(),
            anchor.data_ptr(),
            self.w.emb.data_ptr(),
            self.w.w_tok.data_ptr(),
            self.ptok.data_ptr(),
            pool.data_ptr(),
            midx.data_ptr(),
            self.scratch.data_ptr(),
            self.phid.data_ptr(),
            self.w.a_log.data_ptr(),
            self.w.dt_bias.data_ptr(),
            sm.w_out_img.data_ptr(),
            self.part.data_ptr(),
            self.rfrag.data_ptr(),
            self.img_s.data_ptr(),
            self.rowmul_s.data_ptr(),
            self.sub_s.data_ptr(),
            self.base.data_ptr(),
            self.bkeys.data_ptr(),
            self.okey.data_ptr(),
            self.tokens.data_ptr(),
        ]
        _module(self.prev.device).loop(
            ptrs,
            b,
            self.nscore,
            pool.stride(0),
            float(self.w.eps),
            float(sm.qscale),
            float(sm.rup),
            self._pointer_args(logits, tlen, ridx),
            float(sm.bgo),
            float(sm.boostk),
        )
        return self.tokens[:b]
