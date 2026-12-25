# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Persistent GDN head with the learned bigram pointer.

Non-head blocks look up earlier matches while the head updates its state.
The gate combines successor, slot and hidden features with the head logit.
The value read changes the low-rank bias, and the successor receives a
separate boost even when it is outside the frequent-token subset. The
pointer stages are spliced at unique anchors in the shared-memory kernel."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.cpp_extension import load_inline

from . import fast_markov_smem as FMS
from .hardware import cuda_flags, current_arch

BLOCK = FMS.BLOCK
GROWS, VROWS, KV, WS, WV = 128, 256, 1024, 1296, 1280  # the 4B (4 KV heads); ptr_dims
HEAD = 256  # head_dim of the pointer layer
_VERSION = 1


def ptr_dims(kv_heads: int) -> tuple[int, int, int]:
    """``(KV, WS, WV)`` for a pointer layer with ``kv_heads`` heads of 256: the V row,
    gate_in's successor columns (11 features | pad to 16 | embedding 256 | V) and the
    value rows (embedding 256 | V). 4 heads (the 4B): 1024 / 1296 / 1280; 2 heads (the
    2B): 512 / 784 / 768."""
    if kv_heads not in (2, 4):
        raise ValueError(f"pointer kernel: {kv_heads} KV heads (2 or 4 supported)")
    kv = HEAD * kv_heads
    return kv, 16 + VROWS + kv, VROWS + kv


def _kv_lanes(s: str, kv_heads: int) -> str:
    """The V row in the successor GEMV for ``kv_heads`` heads. 4 heads: 32 values
    (4 uint4) per lane, the per-head RMS norm over 8 lanes (the kernel as written).
    2 heads: 16 values (2 uint4) per lane, the norm over 16 lanes."""
    if kv_heads == 4:
        return s
    nv = HEAD * kv_heads // 32
    nu = nv // 8
    reps = [
        ("lane * 4;", f"lane * {nu};", 2),
        ("k < 4; ++k", f"k < {nu}; ++k", 2),
        ("k < 32; ++k", f"k < {nv}; ++k", 3),
        ("v32[32]", f"v32[{nv}]", 1),
        ("v32", f"v{nv}", 8),
        (
            "        ss += __shfl_xor_sync(0xffffffffu, ss, 4);\n",
            "".join(
                f"        ss += __shfl_xor_sync(0xffffffffu, ss, {o});\n"
                for o in (4, 8, 16)
                if o < HEAD // nv
            ),
            1,
        ),
    ]
    for old, new, n in reps:
        if s.count(old) != n:
            raise RuntimeError(
                f"pointer V-row anchor found {s.count(old)} times: {old!r}"
            )
        s = s.replace(old, new)
    return s


def _patch(src: str, anchor: str, new: str) -> str:
    n = src.count(anchor)
    if n != 1:
        raise RuntimeError(f"pointer splice anchor found {n} times: {anchor[:60]!r}")
    return src.replace(anchor, new)


def _ptr_source(kv_heads: int = 4, hv: int = 32) -> str:
    kv, ws, wv = ptr_dims(kv_heads)
    s = FMS._hv_source(hv)
    s = _patch(
        s,
        "#ifndef FMS_TIMING\n#define FMS_TIMING 0\n#endif\n",
        "#ifndef FMS_TIMING\n#define FMS_TIMING 0\n#endif\n"
        f"#define PTR_GROWS {GROWS}\n#define PTR_VROWS {VROWS}\n#define PTR_KV {kv}\n"
        f"#define PTR_WS {ws}\n#define PTR_WV {wv}\n",
    )
    s = _patch(
        s,
        "  long long* ts;\n",
        f"""  long long* ts;
  const int* hist;            // token history [rows, hw] (int32)
  const long long* ridx;      // the request's row
  const int* tlen;            // T (committed tokens)
  const int* r2t;             // req_to_token [rows, r2tw] (int32)
  const __nv_bfloat16* vbuf;  // the pointer layer's V pool [slots, {kv_heads}, 256]
  const __nv_bfloat16* wbias; // the head's bias table [V, 256]
  const __nv_bfloat16* wsucc; // gate_in: features | pad | embedding | KV value columns [128, {ws}]
  const __nv_bfloat16* wlow;  // gate_in: rank-vector columns [128, 256]
  const __nv_bfloat16* whl;   // gate_in: head-logit column [128]
  const float* ghid;          // [16, 128]: gate_in bias + hidden columns . hidden_j
  const __nv_bfloat16* wgo;   // gate_out [128]
  const __nv_bfloat16* wval;  // value [256, {wv}]
  u64* lk;                    // [16][NB] lookup words {{tag 8 | q1 28 | q2 28}}
  u64* gs;                    // tagged [16][128]: gate successor part
  u64* rd;                    // tagged [16][256]: value read
  u64* gt;                    // [16] {{tag 8 | succ 24 | g fp32}}
  float* fires;               // [16]: g per step
  int hw, r2tw;
  float bgo, boostk;
""",
    )
    s = _patch(
        s,
        "__global__ void __launch_bounds__(NT, 1) smem_loop_kernel(Params p) {",
        """// z[pos]: the token history below T, the anchor and the drafts from T on.
__device__ __forceinline__ int zat(const int* zrow, const int* pathS, int T, int pos) {
  return pos < T ? __ldg(zrow + pos) : pathS[pos - T];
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

__global__ void __launch_bounds__(NT, 1) smem_loop_kernel(Params p) {""",
    )
    s = _patch(
        s,
        "  long long prev = p.anchor[0];\n",
        """  long long prev = p.anchor[0];
  int* pathS = misc + 8;   // z[T + i], i < 16
  int* lkS = misc + 24;    // q, q2, found, s, succ, in_ctx
  float* featS = red;      // non-head blocks: the 11 slot features (bf16 values)
  const int T = __ldg(p.tlen);
  const long long rrow = __ldg(p.ridx);
  const int* zrow = p.hist + rrow * (long long)p.hw;
  const int* r2row = p.r2t + rrow * (long long)p.r2tw;
""",
    )
    s = _patch(
        s,
        "    if (p.forced != nullptr) prev = p.forced[j - 1];\n",
        """    if (p.forced != nullptr) prev = p.forced[j - 1];
    if (tid == 0) pathS[j - 1] = (int)prev;
    int psucc = -1;
    float boost = 0.f;
""",
    )
    s = _patch(
        s,
        """    if (!is_head) {
      if (j == 1) load_tiles();
      load_logits();
    }
""",
        """    if (!is_head) {
      if (j == 1) load_tiles();
      load_logits();
    }
    if (!is_head) {  // pointer: lookup, then the successor-only GEMV rows
      __syncthreads();  // pathS[j - 1]
      const int nb = b - HV, nnb = NB - HV;
      const int pp = T + j - 1;
      const int za = zat(zrow, pathS, T, pp - 1), zb = (int)prev;
      const int cs = (pp - 1 + nnb - 1) / nnb;
      const int lo = 1 + nb * cs, hi = min(pp, lo + cs);
      int q1 = 0, q2 = 0;
      for (int pos = hi - 1 - tid; pos >= lo; pos -= NT) {  // descending: a thread's first matches are its latest
        if (zat(zrow, pathS, T, pos) == zb && zat(zrow, pathS, T, pos - 1) == za) {
          if (q1 == 0) {
            q1 = pos;
          } else if (q2 == 0) {
            q2 = pos;
            break;
          }
        }
      }
      warp_top2(q1, q2);
      int* scr = reinterpret_cast<int*>(rS);
      if (lane == 0) {
        scr[2 * warp] = q1;
        scr[2 * warp + 1] = q2;
      }
      __syncthreads();
      if (warp == 0) {
        int a1 = lane < NWARP ? scr[2 * lane] : 0, a2 = lane < NWARP ? scr[2 * lane + 1] : 0;
        warp_top2(a1, a2);
        if (lane == 0)
          st_rlx64(reinterpret_cast<long long*>(p.lk + j * NB + b),
                   (long long)(((u64)tag << 56) | ((u64)a1 << 28) | (u64)a2));
        int m1 = 0, m2 = 0;
        for (int i = lane; i < nnb; i += 32) {
          u64 x = ld_rlx64(p.lk + j * NB + HV + i);
          while ((unsigned)(x >> 56) != (unsigned)tag) {
            __nanosleep(FMS_BACKOFF_NS);
            x = ld_rlx64(p.lk + j * NB + HV + i);
          }
          const int x1 = (int)((x >> 28) & 0xFFFFFFFull), x2 = (int)(x & 0xFFFFFFFull);
          if (x1 > m1) {
            m2 = max(m1, x2);
            m1 = x1;
          } else {
            m2 = max(m2, x1);
          }
        }
        warp_top2(m1, m2);
        if (lane == 0) {
          const int q = m1, qq = m2;
          const int found = (q >= 1 && pp >= 1) ? 1 : 0;
          const int qc = max(q, 1);
          const int sp = found ? qc + 1 : 0;
          int ok = found, extra = 0;
#pragma unroll 1
          for (int i = 1; i <= 6; ++i) {
            const int a = qc - 1 - i, c = pp - 1 - i;
            ok = ok && a >= 0 && c >= 0 && zat(zrow, pathS, T, a) == zat(zrow, pathS, T, c);
            extra += ok;
          }
          const int succ = found ? zat(zrow, pathS, T, sp) : 0;
          const int has_prev = found && qq >= 1;
          const int agrees = has_prev && zat(zrow, pathS, T, qq + 1) == succ;
          const int in_ctx = found && sp < T;
          const int length = 2 + extra;
          const float f = (float)found;
          const float base_s = __uint_as_float((unsigned)lrow[succ] << 16);
          featS[0] = f;
          featS[1] = bfr(f * (log1pf((float)max(pp - qc, 0)) / 11.090354888959125f));
          featS[2] = f * (float)(length == 2);
          featS[3] = f * (float)(length == 3);
          featS[4] = f * (float)(length == 4);
          featS[5] = f * (float)(length >= 5);
          featS[6] = f * (float)in_ctx;
          featS[7] = f * (float)has_prev;
          featS[8] = f * (float)agrees;
          featS[9] = bfr(f * ((float)j / 15.f));
          featS[10] = bfr(base_s * f / 16.f);
          lkS[0] = q;
          lkS[1] = qq;
          lkS[2] = found;
          lkS[3] = sp;
          lkS[4] = succ;
          lkS[5] = in_ctx;
        }
      }
      __syncthreads();
      const int gw = nb * NWARP + warp;
      if (lkS[2] && gw < PTR_VROWS + PTR_GROWS) {
        const int succ = lkS[4];
        float e8[8], v32[32], w8[8];
        unpack_bf8(__ldg(reinterpret_cast<const uint4*>(p.emb + (size_t)succ * RR) + lane), e8);
        if (lkS[5]) {
          const int loc = __ldg(r2row + lkS[3]);
          const uint4* vp = reinterpret_cast<const uint4*>(p.vbuf + (size_t)loc * PTR_KV) + lane * 4;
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
        for (int k = 0; k < 32; ++k) v32[k] = bfr(v32[k] * vs);
        float acc = 0.f;
        const __nv_bfloat16* wr;
        int eoff, voff;
        if (gw < PTR_VROWS) {
          wr = p.wval + (size_t)gw * PTR_WV;
          eoff = 0;
          voff = 256;
        } else {
          wr = p.wsucc + (size_t)(gw - PTR_VROWS) * PTR_WS;
          eoff = 16;
          voff = 272;
          if (lane < 11) acc += __bfloat162float(wr[lane]) * featS[lane];
        }
        unpack_bf8(__ldg(reinterpret_cast<const uint4*>(wr + eoff) + lane), w8);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc += w8[i] * e8[i];
        const uint4* wv = reinterpret_cast<const uint4*>(wr + voff) + lane * 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          unpack_bf8(__ldg(wv + k), w8);
#pragma unroll
          for (int i = 0; i < 8; ++i) acc += w8[i] * v32[8 * k + i];
        }
        acc = warp_sum(acc);
        if (lane == 0) {
          if (gw < PTR_VROWS)
            st_tag(p.rd + (size_t)j * PTR_VROWS + gw, bfr(acc), tg);
          else
            st_tag(p.gs + (size_t)j * PTR_GROWS + gw - PTR_VROWS, acc, tg);
        }
      }
    }
""",
    )
    s = _patch(
        s,
        "    stamp(p, 16 * j + 6);\n",
        """    if (b == NB - 1) {  // the gate {succ, g}
      const int found = lkS[2], succ = lkS[4];
      float gval = 0.f;
      if (found) {
        float* rsm = hq;   // r (256): hq, hk are head-block buffers
        float* pre = ho;   // 128
        if (tid < RR) rsm[tid] = rv;
        __syncthreads();
        float r8[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) r8[i] = rsm[8 * lane + i];
#pragma unroll 1
        for (int k = 0; k < 8; ++k) {
          const int c = warp * 8 + k;
          float w8[8];
          unpack_bf8(__ldg(reinterpret_cast<const uint4*>(p.wlow + (size_t)c * RR) + lane), w8);
          float a = 0.f;
#pragma unroll
          for (int i = 0; i < 8; ++i) a += w8[i] * r8[i];
          a = warp_sum(a);
          if (lane == 0) pre[c] = a;
        }
        if (warp == 0) {
          float w8[8];
          unpack_bf8(__ldg(reinterpret_cast<const uint4*>(p.wbias + (size_t)succ * RR) + lane), w8);
          float a = 0.f;
#pragma unroll
          for (int i = 0; i < 8; ++i) a += r8[i] * w8[i];
          a = warp_sum(a);
          if (lane == 0) misc[44] = __float_as_int(bfr(a / 16.f));
        }
        __syncthreads();
        if (tid < PTR_GROWS) {
          const float xhl = __int_as_float(misc[44]);
          float zz = pre[tid] + p.ghid[j * PTR_GROWS + tid] +
                     ld_tag(p.gs + (size_t)j * PTR_GROWS + tid, tg) + __bfloat162float(p.whl[tid]) * xhl;
          zz = bfr(zz);
          const float a = bfr(zz / (1.f + __expf(-zz)));
          pre[tid] = a * __bfloat162float(p.wgo[tid]);
        }
        __syncthreads();
        if (warp == 0) {
          float a = (pre[lane] + pre[lane + 32]) + (pre[lane + 64] + pre[lane + 96]);
          a = warp_sum(a);
          const float o = bfr(a + p.bgo);
          gval = 1.f / (1.f + __expf(-o));
        }
      }
      if (tid == 0) {
        const u64 x = ((u64)tag << 56) | ((u64)(unsigned)(found ? succ : 0) << 32) | (u64)__float_as_uint(gval);
        st_rlx64(reinterpret_cast<long long*>(p.gt + j), (long long)x);
        p.fires[j] = gval;
      }
    }
    {  // every block: the gate word, then r' = bf16(r + g * read)
      if (tid == 0) {
        u64 x = ld_rlx64(p.gt + j);
        while ((unsigned)(x >> 56) != (unsigned)tag) {
          __nanosleep(FMS_BACKOFF_NS);
          x = ld_rlx64(p.gt + j);
        }
        misc[40] = (int)((x >> 32) & 0xFFFFFFull);
        misc[41] = (int)(unsigned)x;
      }
      __syncthreads();
      const float gg = __int_as_float(misc[41]);
      if (gg != 0.f) {
        psucc = misc[40];
        boost = gg * p.boostk;
        if (tid < RR) rv = bfr(rv + gg * ld_tag(p.rd + (size_t)j * PTR_VROWS + tid, tg));
      }
    }
    stamp(p, 16 * j + 6);
""",
    )
    s = _patch(
        s,
        "        const float sc = bfr(__bfloat162float(baseS[lrow]) + bias);\n",
        """        float sc = bfr(__bfloat162float(baseS[lrow]) + bias);
        if (idS[lrow] == psucc) sc += boost;
""",
    )
    s = _patch(
        s,
        "          const long long key = make_key(__uint_as_float((unsigned)lh[e] << 16), v0 + e, tag);\n",
        """          float osc = __uint_as_float((unsigned)lh[e] << 16);
          if (v0 + e == psucc) osc += boost;
          const long long key = make_key(osc, v0 + e, tag);
""",
    )
    s = _patch(
        s,
        "            int64_t vchunk, int64_t V, double eps, double qscale, double rup) {\n",
        "            int64_t vchunk, int64_t V, double eps, double qscale, double rup,\n"
        "            std::vector<int64_t> pptrs, std::vector<double> pf) {\n",
    )
    s = _patch(
        s,
        '  TORCH_CHECK(i == (int)ptrs.size(), "pointer count");\n',
        """  TORCH_CHECK(i == (int)ptrs.size(), "pointer count");
  TORCH_CHECK(pptrs.size() == 19 && pf.size() == 2, "pointer-stage arguments");
  int k = 0;
  p.hist = (const int*)pptrs[k++];
  p.ridx = (const long long*)pptrs[k++];
  p.tlen = (const int*)pptrs[k++];
  p.r2t = (const int*)pptrs[k++];
  p.vbuf = (const __nv_bfloat16*)pptrs[k++];
  p.wbias = (const __nv_bfloat16*)pptrs[k++];
  p.wsucc = (const __nv_bfloat16*)pptrs[k++];
  p.wlow = (const __nv_bfloat16*)pptrs[k++];
  p.whl = (const __nv_bfloat16*)pptrs[k++];
  p.ghid = (const float*)pptrs[k++];
  p.wgo = (const __nv_bfloat16*)pptrs[k++];
  p.wval = (const __nv_bfloat16*)pptrs[k++];
  p.lk = (u64*)pptrs[k++];
  p.gs = (u64*)pptrs[k++];
  p.rd = (u64*)pptrs[k++];
  p.gt = (u64*)pptrs[k++];
  p.fires = (float*)pptrs[k++];
  p.hw = (int)pptrs[k++];
  p.r2tw = (int)pptrs[k++];
  p.bgo = (float)pf[0];
  p.boostk = (float)pf[1];
""",
    )
    return _kv_lanes(s, kv_heads)


_CPP_SRC = r"""
#include <torch/extension.h>
void launch(int64_t fmt, int64_t nblocks, int64_t smem, std::vector<int64_t> ptrs, int64_t N,
            int64_t tmax, int64_t lstride, int64_t store, int64_t cache_wtok, int64_t cache_wout,
            int64_t vchunk, int64_t V, double eps, double qscale, double rup,
            std::vector<int64_t> pptrs, std::vector<double> pf);
"""

_MODULES: dict[tuple[int, ...], object] = {}


def _module(
    fmt: int,
    cwt: int,
    cwo: int,
    store: int,
    timing: int,
    kv_heads: int = 4,
    hv: int = 32,
    *,
    device: torch.device | None = None,
) -> object:
    arch = current_arch(device)
    if arch == 90 and (fmt, kv_heads, hv) != (0, 4, 32):
        raise ValueError("Experimental SM90 requires the 4B FP8 pointer kernel")
    key = (fmt, cwt, cwo, store, timing)
    kvtag = "" if kv_heads == 4 else f"kv{kv_heads}_"  # four KV heads by default
    hvtag = "" if hv == 32 else f"hv{hv}_"  # the 2B's GDN head: 16 V heads
    name = (
        f"fast_markov_ptr_v{FMS._VERSION}_{_VERSION}_sm{arch}_{kvtag}{hvtag}"
        + "".join(map(str, key))
    )
    mkey = key + (kv_heads, hv, arch)
    if mkey not in _MODULES:
        _MODULES[mkey] = load_inline(
            name=name,
            cpp_sources=_CPP_SRC,
            cuda_sources=_ptr_source(kv_heads, hv),
            functions=["launch"],
            extra_cuda_cflags=[
                *cuda_flags(arch),
                f"-DFMS_FMT={fmt}",
                f"-DFMS_CWT={cwt}",
                f"-DFMS_CWO={cwo}",
                f"-DFMS_STORE={store}",
                f"-DFMS_TIMING={timing}",
            ],
        )
    return _MODULES[mkey]


class FastMarkovSmemPtrLoop(FMS.FastMarkovSmemLoop):
    """The smem loop with the fused bigram pointer (see the module docstring).

    ``pointer``: the head's ``BigramPointer``; the request's token history
    ``hist [rows, hw]`` (int32: committed ids below T; rows past T are never
    read), ``ridx`` (int64 [1], the request's row), ``tlen`` (int32 [1], T),
    ``r2t [rows, r2tw]`` (int32, position -> V pool row) and the pointer
    layer's V pool ``vbuf [slots, H, 256]`` (H = the pointer's KV heads, 4 on
    the 4B, 2 on the 2B; ``ptr_dims``) are read in the kernel at fixed
    addresses (CUDA-graph safe). ``fires [16]``: g per step (slot j at j)."""

    def __init__(
        self,
        head: torch.nn.Module,
        subset: Tensor,
        pointer: torch.nn.Module,
        hist: Tensor,
        ridx: Tensor,
        tlen: Tensor,
        r2t: Tensor,
        vbuf: Tensor,
        fmt: str = "fp8",
    ) -> None:
        kv_heads = int(
            getattr(
                pointer, "kv_heads", (pointer.value.weight.shape[1] - VROWS) // HEAD
            )
        )
        if getattr(pointer, "head_dim", HEAD) != HEAD:
            raise ValueError(f"pointer head_dim {pointer.head_dim} (kernel: {HEAD})")
        kv, ws, wv = ptr_dims(kv_heads)
        self.kv_heads = (
            kv_heads  # before the base init, which builds the kernel (_variant)
        )
        super().__init__(head, subset, fmt=fmt)
        if any(
            x.device != self.w.w_tok.device
            for x in (hist, ridx, tlen, r2t, vbuf, *pointer.parameters())
        ):
            raise ValueError("Pointer weights and buffers must be on the head device")
        if (
            hist.dtype != torch.int32
            or r2t.dtype != torch.int32
            or tlen.dtype != torch.int32
            or ridx.dtype != torch.int64
        ):
            raise ValueError("hist / r2t / tlen int32, ridx int64")
        if (
            vbuf.dtype != torch.bfloat16
            or vbuf[0].numel() != kv
            or not vbuf.is_contiguous()
        ):
            raise ValueError(f"vbuf: contiguous bf16 [slots, {kv_heads}, 256]")
        if not (hist.is_contiguous() and r2t.is_contiguous()):
            raise ValueError("hist / r2t must be contiguous")
        self.hist, self.ridx, self.tlen, self.r2t, self.vbuf = (
            hist,
            ridx,
            tlen,
            r2t,
            vbuf,
        )
        wg = pointer.gate_in.weight.detach()
        rank, hid = 256, self.w.w_hid.shape[1]
        if wg.shape != (
            GROWS,
            10 + 2 + 2 * rank + kv + hid,
        ) or pointer.value.weight.shape != (
            VROWS,
            wv,
        ):
            raise ValueError(
                f"pointer shapes {tuple(wg.shape)} {tuple(pointer.value.weight.shape)}"
            )
        dev = wg.device
        bf = {"dtype": torch.bfloat16, "device": dev}
        self.wsucc = torch.zeros(GROWS, ws, **bf)
        self.wsucc[:, :11] = wg[:, :11]
        self.wsucc[:, 16 : 16 + rank] = wg[:, 12 : 12 + rank]
        self.wsucc[:, 16 + rank :] = wg[:, 12 + rank : 12 + rank + kv]
        self.whl = wg[:, 11].contiguous()
        self.whid = wg[:, 12 + rank + kv : 12 + rank + kv + hid].contiguous()
        self.wlow = wg[:, 12 + rank + kv + hid :].contiguous()
        self.bg = pointer.gate_in.bias.detach().float()
        self.wgo = pointer.gate_out.weight.detach().reshape(-1).contiguous()
        self.bgo = float(pointer.gate_out.bias.detach().float().item())
        self.wval = pointer.value.weight.detach().contiguous()
        self.boostk = float(F.softplus(pointer.scale.detach().float()).item())
        f32 = {"dtype": torch.float32, "device": dev}
        u64 = {"dtype": torch.int64, "device": dev}
        self.ghid = torch.zeros(BLOCK, GROWS, **f32)
        self.lk = torch.zeros(BLOCK, self.blocks, **u64)
        self.gs = torch.zeros(BLOCK, GROWS, **u64)
        self.rd = torch.zeros(BLOCK, VROWS, **u64)
        self.gt = torch.zeros(BLOCK, **u64)
        self.fires = torch.zeros(BLOCK, **f32)

    def _variant(self, timing: bool) -> object:
        return _module(
            0 if self.fmt == "fp8" else 1,
            self.cache[0],
            self.cache[1],
            int(self.store),
            int(timing),
            self.kv_heads,
            self.w.num_v_heads,
            device=self.w.w_tok.device,
        )

    def setup(self, hidden: Tensor, logits: Tensor) -> None:
        super().setup(hidden, logits)
        torch.mm(hidden[0], self.whid.t(), out_dtype=torch.float32, out=self.ghid)
        self.ghid.add_(self.bg)

    def loop(
        self,
        anchor: Tensor,
        state0: Tensor,
        forced: Tensor | None = None,
        ts: Tensor | None = None,
    ) -> Tensor:
        w = self.w
        if any(
            x is not None and x.device != w.w_tok.device
            for x in (anchor, state0, forced, ts)
        ):
            raise ValueError("Persistent inputs must be on the head device")
        anchor = anchor.reshape(-1)
        if anchor.dtype != torch.int64 or state0.dtype != torch.float32:
            raise ValueError("anchor int64, state0 fp32")
        if forced is not None:
            forced = forced.reshape(-1)
            if forced.dtype != torch.int64:
                raise ValueError("forced int64")
        ptrs = [
            anchor.data_ptr(),
            0 if forced is None else forced.data_ptr(),
            state0.data_ptr(),
            w.emb.data_ptr(),
            w.w_tok.data_ptr(),
            self.phid.data_ptr(),
            self.ptok.data_ptr(),
            w.a_log.data_ptr(),
            w.dt_bias.data_ptr(),
            self.w_out_img.data_ptr(),
            self.part.data_ptr(),
            self.rt.data_ptr(),
            self.img.data_ptr(),
            self.rowmul.data_ptr(),
            self.subset.data_ptr(),
            self.tstart.data_ptr(),
            self.logits.data_ptr(),
            self.outmask.data_ptr(),
            self.keys.data_ptr(),
            self.epoch.data_ptr(),
            self.tokens.data_ptr(),
            self.r_out.data_ptr(),
            self.bias_out.data_ptr(),
            0 if ts is None else ts.data_ptr(),
        ]
        pptrs = [
            self.hist.data_ptr(),
            self.ridx.data_ptr(),
            self.tlen.data_ptr(),
            self.r2t.data_ptr(),
            self.vbuf.data_ptr(),
            w.w_bias.data_ptr(),
            self.wsucc.data_ptr(),
            self.wlow.data_ptr(),
            self.whl.data_ptr(),
            self.ghid.data_ptr(),
            self.wgo.data_ptr(),
            self.wval.data_ptr(),
            self.lk.data_ptr(),
            self.gs.data_ptr(),
            self.rd.data_ptr(),
            self.gt.data_ptr(),
            self.fires.data_ptr(),
            self.hist.shape[1],
            self.r2t.shape[1],
        ]
        self._variant(ts is not None).launch(
            0 if self.fmt == "fp8" else 1,
            self.blocks,
            self.smem,
            ptrs,
            self.n,
            self.tmax,
            self.logits.stride(0),
            int(self.store),
            self.cache[0],
            self.cache[1],
            self.vchunk,
            self.vocab,
            float(w.eps),
            float(self.qscale),
            float(self.rup),
            pptrs,
            [self.bgo, self.boostk],
        )
        return self.tokens[1:].view(1, BLOCK - 1)
