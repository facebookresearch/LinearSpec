# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Persistent GDN head: one block per SM keeps its vocabulary tiles in shared
memory for the 15 sequential steps. Each step adds a bias to the selected
vocabulary rows; the argmax still ranges over the full vocabulary. The
pointer specialization inserts its lookup and gate into this kernel."""

from __future__ import annotations

import math

import torch
import triton
from torch import Tensor

from . import fast_markov as FM
from .hardware import fused_arch

STEPS = FM.STEPS
BLOCK = FM.BLOCK
FP8_MAX = 448.0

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
#define NSTEPS 15
#define FIXED 4864
// Compile-time variant (one module per variant keeps the per-step code small: the
// head SMs' instruction stream is not retained in the instruction cache otherwise).
#ifndef FMS_FMT
#define FMS_FMT 0
#endif
#ifndef FMS_CWT
#define FMS_CWT 0
#endif
#ifndef FMS_CWO
#define FMS_CWO 0
#endif
#ifndef FMS_STORE
#define FMS_STORE 0
#endif
#ifndef FMS_BACKOFF_NS
#define FMS_BACKOFF_NS 32
#endif
#ifndef FMS_TIMING
#define FMS_TIMING 0
#endif

typedef unsigned long long u64;

struct Params {
  const long long* anchor;
  const long long* forced;
  const float* state0;
  const __nv_bfloat16* emb;
  const __nv_bfloat16* w_tok;
  const float* phid;
  u64* ptok;  // tagged
  const float* a_log;
  const float* dt_bias;
  const __nv_bfloat16* w_out;
  u64* part;  // tagged [16][HV][RR]
  u64* rt;    // tagged [16][RR]
  const uint4* wimg;
  const float* rowmul;
  const int* sub_ids;
  const int* tstart;
  const __nv_bfloat16* logits;  // [16, lstride]: slot j's logits in row j
  const unsigned char* outmask;  // bit e of byte i: token 8 i + e is outside the subset
  long long* keys;
  int* epoch;
  long long* tokens;
  __nv_bfloat16* r_out;
  __nv_bfloat16* bias_out;
  long long* ts;
  int N, tmax, lstride, store, cache_wtok, cache_wout, vchunk, V;
  float eps, qscale, rup, rdown;
};

__device__ __forceinline__ float bfr(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}
// Two fp32 rounded to bf16 and back with one conversion instruction.
__device__ __forceinline__ float2 bfr2(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  const unsigned u = *reinterpret_cast<unsigned*>(&h);
  return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xFFFF0000u));
}
__device__ __forceinline__ void st_tag(u64* p, float v, unsigned tg) {
  const u64 x = ((u64)tg << 32) | (u64)__float_as_uint(v);
  asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" ::"l"(p), "l"(x) : "memory");
}
__device__ __forceinline__ u64 ld_rlx64(const void* p) {
  u64 x;
  asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(x) : "l"(p) : "memory");
  return x;
}
// Spin until the 64-bit word carries tag tg; return its value half.
__device__ __forceinline__ float ld_tag(const u64* p, unsigned tg) {
  u64 x = ld_rlx64(p);
  while ((unsigned)(x >> 32) != tg) {
    __nanosleep(FMS_BACKOFF_NS);  // fewer polls in flight: less L2 contention for the writers
    x = ld_rlx64(p);
  }
  return __uint_as_float((unsigned)x);
}
__device__ __forceinline__ void st_rlx32(unsigned* p, unsigned v) {
  asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ unsigned ld_rlx32(const unsigned* p) {
  unsigned x;
  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(x) : "l"(p) : "memory");
  return x;
}
__device__ __forceinline__ void st_rlx64(long long* p, long long v) {
  asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ void prefetch_l2(const void* p) {
  asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
  unsigned s = (unsigned)__cvta_generic_to_shared(smem);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;");
}
__device__ __forceinline__ void cp_async_wait_all() {
  asm volatile("cp.async.wait_all;" ::: "memory");
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
  return x;
}
__device__ __forceinline__ float warp_maxf(float x) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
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
__device__ __forceinline__ void stamp(const Params& p, int slot) {
  if (FMS_TIMING && blockIdx.x == 0 && threadIdx.x == 0) {
    long long c;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c)::"memory");
    p.ts[slot] = c;
  }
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
// e4m3 bytes (b0, b1, b2, b3) of x -> fp16x2 (b0, b2) and (b1, b3), times 2^-8 (exact).
__device__ __forceinline__ unsigned e4m3_lo(unsigned x) {
  return ((x << 8) & 0x80008000u) | ((x << 7) & 0x3F803F80u);
}
__device__ __forceinline__ unsigned e4m3_hi(unsigned x) {
  return (x & 0x80008000u) | ((x >> 1) & 0x3F803F80u);
}
__device__ __forceinline__ unsigned pack_h2(float a, float b) {
  __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<unsigned*>(&h);
}
__device__ __forceinline__ unsigned pack_b2(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<unsigned*>(&h);
}
__device__ __forceinline__ void mma_f16(float* c, unsigned a0, unsigned a1, unsigned a2,
                                        unsigned a3, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
      "{%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_bf16(float* c, unsigned a0, unsigned a1, unsigned a2,
                                         unsigned a3, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
      "{%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// Keys ordered by fp32 score, then by lower id; bits 24..31: the launch tag.
__device__ __forceinline__ long long make_key(float sc, int id, int tag) {
  int bits = __float_as_int(sc);
  bits ^= ((bits >> 31) & 0x7FFFFFFF);
  const u64 hi = (u64)(unsigned)bits << 32;
  const unsigned lo = ((unsigned)tag << 24) | (unsigned)(0xFFFFFF - id);
  return (long long)(hi | lo);
}
__device__ __forceinline__ int key_id(long long k) {
  return 0xFFFFFF - (int)(k & 0xFFFFFF);
}

__global__ void __launch_bounds__(NT, 1) smem_loop_kernel(Params p) {
  constexpr int FMT = FMS_FMT;
  constexpr bool CWT = FMS_CWT, CWO = FMS_CWO, STORE = FMS_STORE;
  constexpr int TB = FMT == 0 ? 4096 : 8192;  // bytes per 16-row tile
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int b = blockIdx.x, NB = gridDim.x;
  const int t0 = p.tstart[b];
  const int nt = p.tstart[b + 1] - t0;
  const bool is_head = b < HV;
  const int h = b;
  const int rpb = (PROWS + NB - HV - 1) / (NB - HV);  // token projection rows: non-head blocks
  const int r0 = is_head ? 0 : (b - HV) * rpb, r1 = is_head ? 0 : min(PROWS, r0 + rpb);

  float* rS = reinterpret_cast<float*>(smem);  // 256 + 16 (padded)
  float* hq = rS + 272;
  float* hk = hq + 128;
  float* hv = hk + 128;
  float* ho = hv + 128;
  float* red = ho + 128;    // 64
  float* red2 = red + 64;   // 256
  long long* keyS = reinterpret_cast<long long*>(red2 + 256);  // 16
  long long* okeyS = keyS + 16;                               // 16
  int* misc = reinterpret_cast<int*>(okeyS + 16);
  float* rowmulS = reinterpret_cast<float*>(smem + FIXED);
  int* idS = reinterpret_cast<int*>(rowmulS + p.tmax * 16);
  __nv_bfloat16* baseS = reinterpret_cast<__nv_bfloat16*>(idS + p.tmax * 16);
  unsigned char* wtokS = smem + FIXED + p.tmax * 160;
  unsigned char* woutS = wtokS;  // head blocks: the w_out slice in place of w_tok rows
  unsigned char* wS = wtokS + (is_head ? (CWO ? 65536 : 0) : (CWT ? rpb * 512 : 0));

  stamp(p, 0);
  const int ep1 = __ldcg(p.epoch) + 1;
  const int tag = ep1 & 0xFF;
  // Small loads first, then the bulk copies (group 1: w_tok rows or the w_out slice;
  // group 2: the W_sub tiles, issued by non-head blocks after step 1's token projection).
  const int hrow = tid >> 2, qd = tid & 3;  // state row (value dim), column quarter
  float S[32];  // S[4 m + e]: column 16 m + 4 qd + e
  float a_log = 0.f, dt_b = 0.f;
  if (is_head) {
#pragma unroll
    for (int m = 0; m < 8; ++m)
#pragma unroll
      for (int e = 0; e < 4; ++e)
        S[4 * m + e] = p.state0[(size_t)h * DK * DV + (16 * m + 4 * qd + e) * DV + hrow];
    a_log = p.a_log[h];
    dt_b = p.dt_bias[h];
  }
  long long prev = p.anchor[0];
  const int v0 = b * p.vchunk + tid * 8;  // this thread's 8 tokens of the block's vocabulary chunk
  const unsigned om = (tid * 8 < p.vchunk && v0 < p.V) ? p.outmask[v0 >> 3] : 0u;
  for (int i = tid; i < nt * 4; i += NT) {  // group 1 (with the caches below)
    cp_async16(reinterpret_cast<uint4*>(idS) + i, reinterpret_cast<const uint4*>(p.sub_ids + t0 * 16) + i);
    if (FMT == 0)
      cp_async16(reinterpret_cast<uint4*>(rowmulS) + i, reinterpret_cast<const uint4*>(p.rowmul + t0 * 16) + i);
  }
  auto load_tiles = [&]() {
    const uint4* src = p.wimg + (size_t)t0 * (TB / 16);
    for (int i = tid; i < nt * (TB / 16); i += NT) cp_async16(reinterpret_cast<uint4*>(wS) + i, src + i);
    cp_async_commit();
  };
  if (CWT && !is_head) {
    const uint4* src = reinterpret_cast<const uint4*>(p.w_tok + (size_t)r0 * RR);
    for (int i = tid; i < (r1 - r0) * 32; i += NT) cp_async16(reinterpret_cast<uint4*>(wtokS) + i, src + i);
  }
  if (is_head && CWO) {
    const uint4* src = reinterpret_cast<const uint4*>(p.w_out) + (size_t)h * 4096;
    for (int c = tid; c < 4096; c += NT) cp_async16(reinterpret_cast<uint4*>(woutS) + c, src + c);
  }
  cp_async_commit();
  if (is_head) load_tiles();
  const int t4 = lane & 3, g = lane >> 2;

  stamp(p, 1);
  for (int j = 1; j <= NSTEPS; ++j) {
    const unsigned tg = (unsigned)(ep1 * 16 + j);
    if (p.forced != nullptr) prev = p.forced[j - 1];
    stamp(p, 16 * j);
    // slot j's logits: this block's subset rows (gathered) and its vocabulary chunk
    const unsigned short* lrow = reinterpret_cast<const unsigned short*>(p.logits) + (size_t)j * p.lstride;
    unsigned short braw0 = 0, braw1 = 0;
    uint4 lv = make_uint4(0, 0, 0, 0);
    auto load_logits = [&]() {  // issued where the block has slack (consumed before the scores)
      if (tid < nt * 16) braw0 = __ldg(lrow + idS[tid]);
      if (tid + NT < nt * 16) braw1 = __ldg(lrow + idS[tid + NT]);
      if (om) lv = __ldg(reinterpret_cast<const uint4*>(lrow + v0));
    };
    if (j == 1) {
      if (is_head)
        cp_async_wait<1>();
      else
        cp_async_wait<0>();
      __syncthreads();
    }
    {  // token projection: rows [r0, r1) of w_tok @ emb[prev] (fp32), tagged
      float e[8];
      unpack_bf8(__ldg(reinterpret_cast<const uint4*>(p.emb + prev * RR) + lane), e);
      for (int rb = r0 + warp; rb < r1; rb += 5 * NWARP) {
        float acc[5];
#pragma unroll
        for (int k = 0; k < 5; ++k) {
          const int row = rb + k * NWARP;
          acc[k] = 0.f;
          if (row < r1) {
            float w[8];
            const uint4 w4 = CWT
                                 ? reinterpret_cast<const uint4*>(wtokS + (row - r0) * 512)[lane]
                                 : __ldg(reinterpret_cast<const uint4*>(p.w_tok + (size_t)row * RR) + lane);
            unpack_bf8(w4, w);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[k] += w[i] * e[i];
          }
        }
#pragma unroll
        for (int k = 0; k < 5; ++k) acc[k] = warp_sum(acc[k]);
        if (lane == 0) {
#pragma unroll
          for (int k = 0; k < 5; ++k)
            if (rb + k * NWARP < r1) st_tag(p.ptok + rb + k * NWARP, acc[k], tg);
        }
      }
    }
    stamp(p, 16 * j + 1);
    if (!is_head) {
      if (j == 1) load_tiles();
      load_logits();
    }
    if (is_head) {
      const int kh = h / RATIO;
      const float* prow = p.phid + (size_t)j * PROWS;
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
        const float x = bfr(ld_tag(p.ptok + row, tg) + ph);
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
      __syncthreads();
      stamp(p, 16 * j + 2);
      float sq, sk;
      {  // every warp: the squared norms of q and k (no barrier)
        const float4 q4 = reinterpret_cast<const float4*>(hq)[lane];
        const float4 k4 = reinterpret_cast<const float4*>(hk)[lane];
        sq = warp_sum((bfr(q4.x * q4.x) + bfr(q4.y * q4.y)) + (bfr(q4.z * q4.z) + bfr(q4.w * q4.w)));
        sk = warp_sum((bfr(k4.x * k4.x) + bfr(k4.y * k4.y)) + (bfr(k4.z * k4.z) + bfr(k4.w * k4.w)));
      }
      const float beta = red[40], decay = red[41];
      __syncthreads();
      stamp(p, 16 * j + 13);
      if (tid < 128)
        hq[tid] = bfr(hq[tid] * rsqrtf(sq + 1e-6f) * p.qscale);
      else if (tid < 256)
        hk[tid - 128] = bfr(hk[tid - 128] * rsqrtf(sk + 1e-6f));
      __syncthreads();
      stamp(p, 16 * j + 14);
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
      stamp(p, 16 * j + 15);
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
      __syncthreads();
      stamp(p, 16 * j + 3);
      if (warp < 4) {  // the RMS norm (warps 0-3 each sum all of o) and normed
        const float4 o4 = reinterpret_cast<const float4*>(ho)[lane];
        const float ss = warp_sum((o4.x * o4.x + o4.y * o4.y) + (o4.z * o4.z + o4.w * o4.w));
        const float scl = rsqrtf(ss / DV + p.eps);
        hv[tid] = bfr(ho[tid] * scl);  // hv is free now
      }
      __syncthreads();
      {  // out partial: part[j, h, o] = w_out[o, h-slice] . normed (tagged)
        const int oo = tid >> 1, hf = tid & 1;
        float acc = 0.f;
#pragma unroll 2
        for (int k = 0; k < 8; ++k) {
          float w[8];
          const uint4 w4 = CWO
                               ? reinterpret_cast<const uint4*>(woutS)[k * NT + tid]
                               : __ldg(reinterpret_cast<const uint4*>(p.w_out) + (size_t)h * 4096 + k * NT + tid);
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
        if (hf == 0) st_tag(p.part + ((size_t)j * HV + h) * RR + oo, acc, tg);
      }
      stamp(p, 16 * j + 4);
      load_logits();
      {
      // reduce-scatter: this head sums columns [8 h, 8 h + 8) over the 32 heads
      if (tid < 256) {
        const int c = 8 * h + (tid & 7), hh = tid >> 3;
        red2[tid] = ld_tag(p.part + ((size_t)j * HV + hh) * RR + c, tg);
      }
      __syncthreads();
      if (tid < 8) {
        float s = 0.f;
#pragma unroll
        for (int hh = 0; hh < HV; ++hh) s += red2[hh * 8 + tid];
        st_tag(p.rt + (size_t)j * RR + 8 * h + tid, bfr(s), tg);
      }
      }
      stamp(p, 16 * j + 5);
    }
    float rv = 0.f;
    if (tid < RR) {  // r (bf16 values), the same in every block
      rv = ld_tag(p.rt + (size_t)j * RR + tid, tg);
      if (STORE && b == 0) p.r_out[(j - 1) * RR + tid] = __float2bfloat16_rn(rv);
    }
    stamp(p, 16 * j + 6);
    // fp8: r * 2^e2 in fp16, e2 static (|r| * 2^e2 <= 65504 by the host's bound; exact for
    // bf16 values in fp16's normal range)
    const float down = FMT == 0 ? p.rdown : 1.f;
    if (FMT == 0) rv *= p.rup;
    if (tid < RR) {  // r into the mma B fragments: (step s, lane t4, word, half)
      const int t4f = tid >> 6, sf = (tid >> 2) & 15, i = tid & 3;
      unsigned short* bh = reinterpret_cast<unsigned short*>(rS);
      if (FMT == 0) {
        const __half x = __float2half_rn(rv);
        bh[((sf * 4 + t4f) * 2 + (i & 1)) * 2 + (i >> 1)] = *reinterpret_cast<const unsigned short*>(&x);
      } else {
        const __nv_bfloat16 x = __float2bfloat16_rn(rv);
        bh[((sf * 4 + t4f) * 2 + (i >> 1)) * 2 + (i & 1)] = *reinterpret_cast<const unsigned short*>(&x);
      }
    }
    {
      unsigned short* bs = reinterpret_cast<unsigned short*>(baseS);
      if (tid < nt * 16) bs[tid] = braw0;
      if (tid + NT < nt * 16) bs[tid + NT] = braw1;
    }
    cp_async_wait_all();
    __syncthreads();
    stamp(p, 16 * j + 7);
    stamp(p, 16 * j + 11);
    const uint2* bS = reinterpret_cast<const uint2*>(rS) + t4;  // bS[4 s]: step s, this lane
    long long best = LLONG_MIN;
    for (int tl = warp; tl < nt; tl += NWARP) {
      const uint4* wt = reinterpret_cast<const uint4*>(wS + (size_t)tl * TB) + lane;
      float c0[4] = {0.f, 0.f, 0.f, 0.f}, c1[4] = {0.f, 0.f, 0.f, 0.f};
      if (FMT == 0) {
#pragma unroll 1
        for (int q = 0; q < 4; ++q) {
          const uint4 x0 = wt[q * 32];
          const uint4 x1 = wt[(4 + q) * 32];
          const uint2 b0 = bS[(4 * q) * 4], b1 = bS[(4 * q + 1) * 4];
          const uint2 b2 = bS[(4 * q + 2) * 4], b3 = bS[(4 * q + 3) * 4];
          mma_f16(c0, e4m3_lo(x0.x), e4m3_lo(x1.x), e4m3_hi(x0.x), e4m3_hi(x1.x), b0.x, b0.y);
          mma_f16(c1, e4m3_lo(x0.y), e4m3_lo(x1.y), e4m3_hi(x0.y), e4m3_hi(x1.y), b1.x, b1.y);
          mma_f16(c0, e4m3_lo(x0.z), e4m3_lo(x1.z), e4m3_hi(x0.z), e4m3_hi(x1.z), b2.x, b2.y);
          mma_f16(c1, e4m3_lo(x0.w), e4m3_lo(x1.w), e4m3_hi(x0.w), e4m3_hi(x1.w), b3.x, b3.y);
        }
      } else {
#pragma unroll 1
        for (int q = 0; q < 8; ++q) {
          const uint4 x0 = wt[q * 32];
          const uint4 x1 = wt[(8 + q) * 32];
          const uint2 b0 = bS[(2 * q) * 4], b1 = bS[(2 * q + 1) * 4];
          mma_bf16(c0, x0.x, x1.x, x0.y, x1.y, b0.x, b0.y);
          mma_bf16(c1, x0.z, x1.z, x0.w, x1.w, b1.x, b1.y);
        }
      }
      if (t4 < 2) {
        const float acc = t4 == 0 ? (c0[0] + c1[0]) : (c0[2] + c1[2]);
        const int lrow = tl * 16 + g + 8 * t4;
        const float bias = FMT == 0 ? bfr(rowmulS[lrow] * (acc * down)) : bfr(acc);
        const float sc = bfr(__bfloat162float(baseS[lrow]) + bias);
        const long long key = make_key(sc, idS[lrow], tag);
        best = key > best ? key : best;
        if (STORE)
          p.bias_out[(size_t)(j - 1) * p.N + t0 * 16 + lrow] = __float2bfloat16_rn(bias);
      }
    }
    if (om) {  // the outside tokens of the block's vocabulary chunk keep their logits
      const unsigned short* lh = reinterpret_cast<const unsigned short*>(&lv);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        if ((om >> e) & 1u) {
          const long long key = make_key(__uint_as_float((unsigned)lh[e] << 16), v0 + e, tag);
          best = key > best ? key : best;
        }
      }
    }
    stamp(p, 16 * j + 12);
    best = warp_max64(best);
    if (lane == 0) keyS[warp] = best;
    __syncthreads();
    stamp(p, 16 * j + 8);
    if (tid == 0) {
      long long m = keyS[0];
#pragma unroll
      for (int w = 1; w < NWARP; ++w) m = keyS[w] > m ? keyS[w] : m;
      st_rlx64(p.keys + j * NB + b, m);
      if (j < NSTEPS) {  // the local winner's embedding row -> L2
        const __nv_bfloat16* e = p.emb + (size_t)key_id(m) * RR;
        prefetch_l2(e);
        prefetch_l2(e + 64);
        prefetch_l2(e + 128);
        prefetch_l2(e + 192);
      }
    }
    stamp(p, 16 * j + 9);
    if (warp == 0) {
      long long m;
      while (true) {
        bool ok = true;
        m = LLONG_MIN;
        for (int i = lane; i < NB; i += 32) {
          const long long k = (long long)ld_rlx64(p.keys + j * NB + i);
          ok &= (int)((k >> 24) & 0xFF) == tag;
          m = k > m ? k : m;
        }
        if (__all_sync(0xffffffffu, ok)) break;
        __nanosleep(FMS_BACKOFF_NS);
      }
      m = warp_max64(m);
      if (lane == 0) misc[0] = key_id(m);
    }
    __syncthreads();
    prev = misc[0];
    stamp(p, 16 * j + 10);
    if (b == 0 && tid == 0) p.tokens[j] = prev;
  }
  stamp(p, 2);
  // Every block read the epoch before publishing its step-15 key.
  if (b == 0 && tid == 0) p.epoch[0] = ep1;
}

void launch(int64_t fmt, int64_t nblocks, int64_t smem, std::vector<int64_t> ptrs, int64_t N,
            int64_t tmax, int64_t lstride, int64_t store, int64_t cache_wtok, int64_t cache_wout,
            int64_t vchunk, int64_t V, double eps, double qscale, double rup) {
  TORCH_CHECK(ptrs.size() == 24, "persistent head: pointer count");
  Params p;
  int i = 0;
  p.anchor = (const long long*)ptrs[i++];
  p.forced = (const long long*)ptrs[i++];
  p.state0 = (const float*)ptrs[i++];
  p.emb = (const __nv_bfloat16*)ptrs[i++];
  p.w_tok = (const __nv_bfloat16*)ptrs[i++];
  p.phid = (const float*)ptrs[i++];
  p.ptok = (u64*)ptrs[i++];
  p.a_log = (const float*)ptrs[i++];
  p.dt_bias = (const float*)ptrs[i++];
  p.w_out = (const __nv_bfloat16*)ptrs[i++];
  p.part = (u64*)ptrs[i++];
  p.rt = (u64*)ptrs[i++];
  p.wimg = (const uint4*)ptrs[i++];
  p.rowmul = (const float*)ptrs[i++];
  p.sub_ids = (const int*)ptrs[i++];
  p.tstart = (const int*)ptrs[i++];
  p.logits = (const __nv_bfloat16*)ptrs[i++];
  p.outmask = (const unsigned char*)ptrs[i++];
  p.keys = (long long*)ptrs[i++];
  p.epoch = (int*)ptrs[i++];
  p.tokens = (long long*)ptrs[i++];
  p.r_out = (__nv_bfloat16*)ptrs[i++];
  p.bias_out = (__nv_bfloat16*)ptrs[i++];
  p.ts = (long long*)ptrs[i++];
  TORCH_CHECK(i == (int)ptrs.size(), "pointer count");
  p.N = (int)N;
  p.tmax = (int)tmax;
  p.lstride = (int)lstride;
  p.store = (int)store;
  p.cache_wtok = (int)cache_wtok;
  p.cache_wout = (int)cache_wout;
  p.vchunk = (int)vchunk;
  p.V = (int)V;
  p.eps = (float)eps;
  p.qscale = (float)qscale;
  p.rup = (float)rup;
  p.rdown = (float)(1.0 / rup);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  TORCH_CHECK(fmt == FMS_FMT && cache_wtok == FMS_CWT && cache_wout == FMS_CWO &&
                  store == FMS_STORE && (p.ts != nullptr) == (FMS_TIMING != 0),
              "module compiled for another variant");
  // Blocks poll one another's tagged words. Capacity alone is not a scheduling
  // guarantee: use a cooperative launch, never fall back to an ordinary grid.
  int device = -1;
  cudaDeviceProp props{};
  C10_CUDA_CHECK(cudaGetDevice(&device));
  C10_CUDA_CHECK(cudaGetDeviceProperties(&props, device));
  TORCH_CHECK(props.major * 10 + props.minor == LS_ARCH && props.multiProcessorCount == LS_SMS &&
              nblocks == props.multiProcessorCount && props.cooperativeLaunch && props.maxThreadsPerBlock >= NT,
              "persistent head: expected a cooperative SM", LS_ARCH, " device with ", LS_SMS, " SMs");
  TORCH_CHECK(nblocks > HV && (nblocks - HV) * NWARP >= 384 && tmax > 0 && tmax <= 2 * NT / 16 &&
              smem > 0 && (size_t)smem <= props.sharedMemPerBlockOptin,
              "persistent head: invalid tile, pointer or shared-memory geometry");
  C10_CUDA_CHECK(cudaFuncSetAttribute(smem_loop_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  cudaFuncAttributes attr{};
  C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, smem_loop_kernel));
  TORCH_CHECK(attr.binaryVersion == LS_ARCH && attr.maxThreadsPerBlock >= NT &&
              attr.maxDynamicSharedSizeBytes >= smem && attr.sharedSizeBytes + smem <= props.sharedMemPerBlockOptin,
              "persistent head: incompatible kernel image or resource limits");
  int active = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, smem_loop_kernel, NT, (size_t)smem));
  TORCH_CHECK(active > 0 && nblocks <= (int64_t)active * props.multiProcessorCount,
              "persistent head: grid cannot be co-resident (", active, " blocks/SM, ", smem, " shared bytes)");
  void* args[] = {&p};
  C10_CUDA_CHECK(cudaLaunchCooperativeKernel(smem_loop_kernel, dim3((unsigned)nblocks), dim3(NT),
                                             args, (size_t)smem, stream));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""

_VERSION = 16
# V heads -> rows of the head's input projection [q | k | v | beta | decay] (16 K heads x 128)
HEAD_ROWS = {32: 8256, 16: 6176}


def _hv_source(hv: int) -> str:
    """The kernel source for ``hv`` V heads over the 16 K heads of 128 (``KEYD``).
    32 (the 4B / 9B heads) is ``_CUDA_SRC`` itself; 16 (the 2B, V / K ratio
    1) sets ``HV`` / ``RATIO`` / ``PROWS``, and head block ``h`` sums columns
    ``[RR / HV * h, RR / HV * (h + 1))`` of ``r`` over the ``HV`` partials. The
    rest of the kernel is written in these defines."""
    if hv == 32:
        return _CUDA_SRC
    if hv not in HEAD_ROWS:
        raise ValueError(f"smem loop: {hv} V heads (16 or 32 supported)")
    cph = 256 // hv
    reps = [
        (
            "#define HV 32\n#define RATIO 2\n#define KEYD 2048\n#define PROWS 8256\n",
            f"#define HV {hv}\n#define RATIO {hv // 16}\n#define KEYD 2048\n"
            f"#define PROWS {HEAD_ROWS[hv]}\n",
        ),
        (
            "// reduce-scatter: this head sums columns [8 h, 8 h + 8) over the 32 heads",
            f"// reduce-scatter: this head sums columns [{cph} h, {cph} h + {cph}) over the {hv} heads",
        ),
        (
            "const int c = 8 * h + (tid & 7), hh = tid >> 3;",
            f"const int c = {cph} * h + (tid & {cph - 1}), hh = tid >> {cph.bit_length() - 1};",
        ),
        ("      if (tid < 8) {\n", f"      if (tid < {cph}) {{\n"),
        ("s += red2[hh * 8 + tid];", f"s += red2[hh * {cph} + tid];"),
        (
            "st_tag(p.rt + (size_t)j * RR + 8 * h + tid, bfr(s), tg);",
            f"st_tag(p.rt + (size_t)j * RR + {cph} * h + tid, bfr(s), tg);",
        ),
    ]
    s = _CUDA_SRC
    for old, new in reps:
        if s.count(old) != 1:
            raise RuntimeError(
                f"smem loop head anchor found {s.count(old)} times: {old!r}"
            )
        s = s.replace(old, new)
    return s


def quantize_fp8_rows(w: Tensor) -> tuple[Tensor, Tensor]:
    """Per-row FP8 e4m3: ``q [N, R]`` (float8_e4m3fn) and ``scale [N]``
    (fp32, ``amax / 448``; 1 for all-zero rows)."""
    wf = w.float()
    amax = wf.abs().amax(dim=1)
    scale = torch.where(amax > 0, amax / FP8_MAX, torch.ones_like(amax))
    q = (wf / scale[:, None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q, scale


def fragment_image(w: Tensor, fmt: str) -> Tensor:
    """``w [N, 256]`` (uint8 e4m3 bits or bf16) in the kernel's shared-memory
    order: per 16-row tile, ``[half, q, g, t4, bytes]`` so lane ``4 g + t4``
    reads row ``g + 8 half``, features ``64 t4 + chunk q``."""
    n, r = w.shape
    assert r == 256 and n % 16 == 0
    if fmt == "fp8":
        x = w.view(torch.uint8).view(n // 16, 2, 8, 4, 4, 16)
    else:
        x = w.view(torch.bfloat16).view(n // 16, 2, 8, 4, 8, 8)
    return x.permute(0, 1, 4, 2, 3, 5).contiguous().view(torch.uint8).view(-1)


class FastMarkovSmemLoop:
    """Weights, workspace and tile layout for the fused pointer kernel."""

    FIXED = 4864

    def __init__(
        self,
        head: torch.nn.Module,
        subset: Tensor,
        fmt: str = "fp8",
        store: bool = False,
        cache: tuple[int, int] | None = None,
    ) -> None:
        if fmt not in ("bf16", "fp8"):
            raise ValueError(f"unknown fmt {fmt}")
        w = self.w = FM.head_weights(head)
        dev = w.w_tok.device
        self.fmt, self.store = fmt, store
        vocab, rank, hv = w.w_bias.shape[0], w.rank, w.num_v_heads
        shapes = (rank, w.head_k_dim, w.head_v_dim, hv, w.num_k_heads, w.rows)
        if shapes != (256, 128, 128, hv, 16, HEAD_ROWS.get(hv)):
            raise ValueError(
                f"kernel is specialized to the GDN head shapes (32 or 16 V heads): {shapes}"
            )
        props = torch.cuda.get_device_properties(dev)
        self.arch = fused_arch(props)
        self.blocks = props.multi_processor_count
        if self.arch == 90 and (
            fmt != "fp8"
            or hv != 32
            or vocab != 248320
            or w.w_hid.shape != (8256, 2560)
            or subset.shape != (65536,)
        ):
            raise ValueError(
                "Experimental SM90 requires the 4B FP8 head with 65,536 bias rows"
            )
        self.subset = subset.to(device=dev, dtype=torch.int32).contiguous()
        n = self.n = self.subset.numel()
        if n % 16 or self.subset.unique().numel() != n:
            raise ValueError("subset: distinct ids, a multiple of 16")
        w_sub = w.w_bias[self.subset.long()].contiguous()
        if fmt == "fp8":
            q, scale = quantize_fp8_rows(w_sub)
            self.rowmul = (scale * 256.0).contiguous()
            self.img = fragment_image(q.view(torch.uint8), fmt)
        else:
            self.rowmul = torch.ones(n, dtype=torch.float32, device=dev)
            self.img = fragment_image(w_sub, fmt)
        # Keep the conservative A100 plan when PyTorch does not report an
        # opt-in limit. CUDA verifies the actual byte count before every launch.
        self.limit = getattr(props, "shared_memory_per_block_optin", 166912)
        self.ntiles = n // 16
        plans = [cache] if cache is not None else [(1, 1), (1, 0), (0, 1), (0, 0)]
        for c in plans:
            plan = self._plan(*c)
            if plan is not None:
                self.cache = c
                self.tstart, self.tmax, self.smem = plan
                break
        else:
            raise ValueError(f"N={n} ({fmt}) does not fit in shared memory")
        # Outside maximum: block b scans tokens [b * vchunk, (b + 1) * vchunk).
        self.vocab = vocab
        self.vchunk = 8 * triton.cdiv(vocab, 8 * self.blocks)
        if self.vchunk > 8 * 512 or vocab % 8:
            raise ValueError("vocabulary chunk must fit one 8-token load per thread")
        outside = torch.ones(self.vchunk * self.blocks, dtype=torch.bool, device=dev)
        outside[self.subset.long()] = False
        outside[vocab:] = False
        bits = 2 ** torch.arange(8, device=dev, dtype=torch.int32)
        self.outmask = (outside.view(-1, 8).int() * bits).sum(1).to(torch.uint8)
        self.logits: Tensor | None = None
        f32 = {"dtype": torch.float32, "device": dev}
        u64 = {"dtype": torch.int64, "device": dev}
        self.phid = torch.empty(BLOCK, w.rows, **f32)
        # Tagged words {fp32 value, step tag}: zero = no tag.
        self.ptok = torch.zeros(w.rows, **u64)
        self.part = torch.zeros(BLOCK, hv, rank, **u64)
        self.rt = torch.zeros(BLOCK, rank, **u64)
        self.keys = torch.zeros(BLOCK, self.blocks, **u64)
        self.epoch = torch.zeros(1, dtype=torch.int32, device=dev)
        self.tokens = torch.zeros(BLOCK, **u64)
        self.r_out = torch.zeros(STEPS, rank, dtype=torch.bfloat16, device=dev)
        self.bias_out = torch.zeros(
            STEPS, n if store else 1, dtype=torch.bfloat16, device=dev
        )
        # w_out as [head, k, o, half, 8]: a warp's 16-B loads read 512 contiguous bytes.
        self.w_out_img = (
            w.w_out.view(rank, hv, 2, 8, 8).permute(1, 3, 0, 2, 4).contiguous()
        )
        # |normed_i| <= sqrt(dv) (RMS norm), so |r_o| <= sqrt(dv) * ||w_out[o, :]||_1;
        # r * rup stays below fp16's maximum (65504).
        bound = 11.6 * w.w_out.float().abs().sum(dim=1).max().item()
        self.rup = 2.0 ** math.floor(math.log2(65504.0 / max(bound, 1e-30)))
        self.qscale = w.head_k_dim**-0.5
        self._variant(False)

    def _plan(self, wtok: int, wout: int) -> tuple[Tensor, int, int] | None:
        """Tiles per block (head blocks first) so that every block's regions
        fit; ``None`` if they cannot."""
        nb, hv = self.blocks, self.w.num_v_heads
        tb = 4096 if self.fmt == "fp8" else 8192
        rpb = triton.cdiv(self.w.rows, nb - hv)
        extra = rpb * 512 if wtok else 0  # non-head blocks
        t = triton.cdiv(self.ntiles, nb)
        for _ in range(8):
            room = self.limit - self.FIXED - t * 160
            cap_n = (room - extra) // tb
            cap_h = (room - (65536 if wout else 0)) // tb
            need = next(
                (
                    x
                    for x in range(1, max(cap_n, cap_h, 0) + 1)
                    if hv * min(cap_h, x) + (nb - hv) * min(cap_n, x) >= self.ntiles
                ),
                None,
            )
            if need is None or cap_h < 1:
                return None
            if need <= t:
                break
            t = need
        counts = [min(cap_h, t)] * hv + [min(cap_n, t)] * (nb - hv)
        excess = sum(counts) - self.ntiles
        while excess > 0:  # trim the fullest blocks, last first
            top = max(counts)
            for i in reversed(range(nb)):
                if excess and counts[i] == top:
                    counts[i] -= 1
                    excess -= 1
        # Every block must publish a tagged winner. Each of the 512 threads
        # stages at most two logits, with 16 rows per tile.
        if min(counts) < 1 or t > 64 or sum(counts) != self.ntiles:
            return None
        sizes = [
            self.FIXED
            + t * 160
            + ((65536 if wout else 0) if i < hv else extra)
            + c * tb
            for i, c in enumerate(counts)
        ]
        if max(sizes) > self.limit:
            return None
        starts = [0]
        for c in counts:
            starts.append(starts[-1] + c)
        tstart = torch.tensor(starts, dtype=torch.int32, device=self.subset.device)
        return tstart, t, max(sizes)

    def setup(self, hidden: Tensor, logits: Tensor) -> None:
        """Per draft: the hidden projection (``phid``); the kernel reads the slots'
        logits itself (``logits [1, 16, V]`` must stay at this address)."""
        h = hidden[0]
        n, k = self.w.w_hid.shape
        if h.shape != (BLOCK, k) or not h.is_contiguous() or k % 128:
            raise ValueError(
                "hidden must be a contiguous [1, 16, H] tensor, H % 128 == 0"
            )
        torch.mm(h, self.w.w_hid.t(), out_dtype=torch.float32, out=self.phid)
        if (
            logits.device != self.w.w_tok.device
            or logits.dtype != torch.bfloat16
            or logits.shape != (1, BLOCK, self.vocab)
        ):
            raise ValueError("Expected bf16 logits [1, 16, V] on the head device")
        slots = logits[0]
        if slots.stride(1) != 1 or slots.data_ptr() % 16 or slots.stride(0) % 8:
            raise ValueError("logits rows must be contiguous and 16-byte aligned")
        self.logits = slots

    def __call__(
        self,
        hidden: Tensor,
        logits: Tensor,
        anchor: Tensor,
        state0: Tensor,
        forced: Tensor | None = None,
    ) -> Tensor:
        """Drafts ``[1, 15]`` (a view of a static buffer). ``forced [1, 16]``:
        teacher forcing, the token before slot ``j`` is ``forced[0, j - 1]``."""
        self.setup(hidden, logits)
        return self.loop(anchor, state0, forced)
