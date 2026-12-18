// SPDX-License-Identifier: Apache-2.0
// Shared device code for the persistent decode kernels (mono MLP, layer pre/post).
#pragma once
#include <cstdint>

#include <c10/util/Float8_e4m3fn.h>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/experimental/clock.hpp>
#include <sycl/ext/oneapi/experimental/prefetch.hpp>

namespace mono_decode_xpu {
namespace mono {
using bf16 = sycl::ext::oneapi::bfloat16;
using fp8 = c10::Float8_e4m3fn;
namespace jm = sycl::ext::oneapi::experimental::matrix;
#ifdef MONO_DECODE_XPU_DG2
constexpr int MWG = 512;                 // threads per work-group (64 sub-groups of 8 on DG2)
constexpr int SG_SZ = 8;
constexpr int MSG = MWG / SG_SZ;
#else
constexpr int MWG = 1024;                // threads per work-group (64 sub-groups: all hardware threads of an Xe core)
constexpr int SG_SZ = 16;
constexpr int MSG = MWG / SG_SZ;
#endif
constexpr int GS = 256;                  // ConvRot group
constexpr int MAXK = 12288;

// W4 layout used by the persistent kernels ("tile-major", repacked once per linear on the host):
//   q: [N/16][K/32][16 lanes][16 B]  = qdata.view(N/16, 16, K/32, 16).permute(0, 2, 1, 3)
//   s: [N/16][K/256][16 lanes][16 B] = s_rel.view(N/16, 16, K/256, 16).permute(0, 2, 1, 3)
// so every K32 step of a 16-column tile is one contiguous 256 B block (row-major rows were 16
// separate 16 B pieces 2-6 KB apart: 14-34% lower single-kernel bandwidth).
struct W4 {
    const int8_t* q;      // tile-major packed nibbles (N * K/2 bytes)
    const fp8* s;         // tile-major relative group scales (N * K/16 bytes)
    const float* sc;      // [N] channel scales
    const float* cb;      // [16] codebook
    int64_t n, k;
};

template <typename T>
inline auto gptr(T* p) {
    return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p);
}
template <typename T>
inline auto lptr(T* p) {
    return sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(p);
}

// Device-wide barrier of the resident work-groups, with the fences spelled out per role. Written as
// all-thread acq_rel device fences, it compiled to one of two forms depending on unrelated code elsewhere
// in the kernel (IGC fence coalescing): group-scope fences on all threads plus thread 0's device fences
// (fast), or a device acquire, i.e. an L1 invalidate (fence.ugm.invalidate.gpu), on every sub-group on both
// sides of every barrier, 6-8 us more per phase. This is the fast form, explicitly: every thread's stores
// are released to its work-group (they are in the Xe core's L1-to-L2 path ahead of thread 0's device
// release, the form the persistent kernels have run and been checked bit for bit with); thread 0 arrives,
// polls and acquires once for the work-group, whose threads share the core's L1 and read other
// work-groups' data only after the second barrier.
inline void grid_sync(sycl::nd_item<1>& it, uint32_t* counter, uint32_t nwg, uint32_t& epoch) {
    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::work_group);
    sycl::group_barrier(it.get_group());
    if (it.get_local_id(0) == 0) {
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space>
            a(*counter);
        const uint32_t target = (++epoch) * nwg;
        sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
        a.fetch_add(1u);
        // poll with an atomic RMW: a plain atomic load can be served stale and never observe
        // the other work-groups' arrivals on Xe2 (measured hang); RMW polling costs ~0.4 us/barrier
        while (a.fetch_add(0u) < target) {
        }
        sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
    } else {
        ++epoch;
    }
    sycl::group_barrier(it.get_group());
}

// the EU math.rsqt (what ESIMD rsqrt lowers to); SPMD sycl::native::rsqrt lowering varies by build
inline float hw_rsqrt(float x) {
#if defined(__SYCL_DEVICE_ONLY__) && !defined(MONO_DECODE_XPU_DG2)
    float r;
    __asm__ volatile("rsqrt (M1, 16) %0(0,0)<1> %1(0,0)<1;1,0>" : "=rw"(r) : "rw"(x));
    return r;
#elif defined(__SYCL_DEVICE_ONLY__)
    return sycl::native::rsqrt(x);
#else
    return sycl::rsqrt(x);
#endif
}

using LPtrU16 = sycl::multi_ptr<uint16_t, sycl::access::address_space::local_space, sycl::access::decorated::no>;
using GPtrU16 = sycl::multi_ptr<const uint16_t, sycl::access::address_space::global_space, sycl::access::decorated::no>;
using LPtrF = sycl::multi_ptr<float, sycl::access::address_space::local_space, sycl::access::decorated::no>;
constexpr int TAB = 128 * 256;
// TAB: pair table [fp8 scale byte < 0x80][two packed codes] -> two INT8 values.
// ACC: minimum SLM split-K accumulators (64 tiles x 128); plan_streams grows them to a launch's share.
constexpr int ACC = 64 * 128;
static_assert(MWG == 1024 || MWG == 512, "pair table build assumes 512 or 1024 threads");

// Exact pair table for one codebook: entry (s << 8 | byte) holds the INT8-grid values of the low and
// high nibble codes of `byte` at FP8 scale byte s, computed with the dec4 formula.
// One INT8-grid value of the dec4 formula (code value c at FP8 scale `scale`), as an unsigned byte.
inline uint32_t pair_code(float c, float scale) {
    const float r = sycl::rint(c * scale);
    const int32_t q = sycl::isnan(r) ? 0 : static_cast<int32_t>(sycl::clamp(r, -127.f, 127.f));
    return uint32_t(q & 0xFF);
}

inline int8_t pair_code_i8(float c, float scale) {
    const float r = sycl::rint(c * scale);
    const int32_t q = sycl::isnan(r) ? 0 : static_cast<int32_t>(sycl::clamp(r, -127.f, 127.f));
    return static_cast<int8_t>(q);
}

// Fast finite-input pair_code (caller ensures scale=0 for fp8==127 and finite codebook values).
inline uint32_t pair_code_fast(float c, float scale) {
    const float r = sycl::rint(c * scale);
    const int32_t q = static_cast<int32_t>(sycl::clamp(r, -127.f, 127.f));
    return uint32_t(q & 0xFF);
}

// Non-negative FP8 E4M3FN byte (0..127) -> float32 (exact match to c10::Float8_e4m3fn).
inline float fp8_u7_to_f32(uint32_t u) {
    const uint32_t u7 = u & 0x7Fu;
    const float norm = sycl::bit_cast<float>((u7 + 960u) << 20);
    const float sub = static_cast<float>(u7) * (1.0f / 512.0f);
    const float v = (u7 < 8u) ? sub : norm;
    return (u7 == 127u) ? sycl::bit_cast<float>(0x7FC00000u) : v;
}

// Same as fp8_u7_to_f32, mapping FP8 NaN (127) -> 0.0f so finite codebooks yield 0 without per-nibble isnan().
inline float fp8_u7_to_f32_nan0(uint32_t u) {
    const uint32_t u7 = u & 0x7Fu;
    const float norm = sycl::bit_cast<float>((u7 + 960u) << 20);
    const float sub = static_cast<float>(u7) * (1.0f / 512.0f);
    const float v = (u7 < 8u) ? sub : norm;
    return (u7 == 127u) ? 0.0f : v;
}

// The pair table depends only on the codebook. A kernel fills a global copy (TAB uint16) at its start,
// spread over all its work-groups (one entry per thread), and after the next grid sync every
// work-group loads it into SLM with 16 B moves from L2: about 0.3 us instead of computing all 32768
// entries in each work-group (about 3 us, on the critical path of every GEMV phase).
template <typename CB>
inline void build_pair_table_global(sycl::nd_item<1>& it, uint16_t* gtab, const CB& cb, uint32_t wg, uint32_t nw) {
    const int t = it.get_local_id(0);
    for (int i = int(wg) * MWG + t; i < TAB; i += int(nw) * MWG) {
        const int byte = i & 255;
        const float scale = static_cast<float>(sycl::bit_cast<fp8>(uint8_t(i >> 8)));
        gtab[i] = uint16_t(pair_code(cb[byte & 15], scale) | (pair_code(cb[byte >> 4], scale) << 8));
    }
}
inline void build_pair_table_global_cached(sycl::nd_item<1>& it, uint16_t* gtab, const float* cb, uint32_t wg, uint32_t nw) {
    const int t = it.get_local_id(0);
    const auto* meta = reinterpret_cast<const uint32_t*>(gtab + TAB);
    const auto* cbu = reinterpret_cast<const uint32_t*>(cb);
    bool hit = (meta[16] == 0xA55AA55Au);
    if (hit && t < 16) hit = (meta[t] == cbu[t]);
    if (sycl::all_of_group(it.get_group(), hit)) return;
    if (wg == 0 && t == 0) reinterpret_cast<uint32_t*>(gtab + TAB)[16] = 0u;
    for (int i = int(wg) * MWG + t; i < TAB; i += int(nw) * MWG) {
        const int byte = i & 255;
        const float scale = static_cast<float>(sycl::bit_cast<fp8>(uint8_t(i >> 8)));
        gtab[i] = uint16_t(pair_code(cb[byte & 15], scale) | (pair_code(cb[byte >> 4], scale) << 8));
    }
}
inline void commit_pair_table_tag(sycl::nd_item<1>& it, uint16_t* gtab, const float* cb) {
    if (it.get_group(0) == 0 && it.get_local_id(0) < 17) {
        auto* meta = reinterpret_cast<uint32_t*>(gtab + TAB);
        if (meta[16] != 0xA55AA55Au) {
            const int t = it.get_local_id(0);
            if (t < 16) meta[t] = reinterpret_cast<const uint32_t*>(cb)[t];
            else meta[16] = 0xA55AA55Au;
        }
    }
}
// SLM copy of the global table; the caller barriers before use
inline void load_pair_table(sycl::nd_item<1>& it, LPtrU16 tab, const uint16_t* gtab) {
    const int t = it.get_local_id(0);
    const auto* src = reinterpret_cast<const uint32_t*>(gtab);
    auto* dst = reinterpret_cast<uint32_t*>(tab.get());
    constexpr int N = TAB / 8 / MWG;  // 16 B moves per thread
    sycl::vec<uint32_t, 4> v[N];
#pragma unroll
    for (int k = 0; k < N; ++k) v[k].load(0, gptr(src + 4 * (t + k * MWG)));
#pragma unroll
    for (int k = 0; k < N; ++k) v[k].store(0, lptr(dst + 4 * (t + k * MWG)));
}

// Each thread owns one byte (t & 255), i.e. a fixed pair of codes, and fills its 32 scale rows
// (t >> 8) + 4j directly from registers: no staged singles, no SLM gathers, no internal barrier.
// Every entry is the same dec4 expression as the staged build. The caller barriers before use.
template <typename CB>
inline void build_pair_table(sycl::nd_item<1>& it, LPtrU16 tab, const CB& cb) {
    const int t = it.get_local_id(0), byte = t & 255;
    const float clo = cb[byte & 15], chi = cb[byte >> 4];
#pragma unroll 4
    for (int s = t >> 8; s < 128; s += MWG / 256) {
        const float scale = static_cast<float>(sycl::bit_cast<fp8>(uint8_t(s)));
        tab[(s << 8) | byte] = uint16_t(pair_code(clo, scale) | (pair_code(chi, scale) << 8));
    }
}

// ---- stream GEMV engine ---------------------------------------------------------------------------
// A phase multiplies one INT8 activation block xq [8, K] by up to three packed-W4 matrices that share
// K. The global tile list (16 output columns per tile; matrices concatenated, or gate/up interleaved
// when PAIR) is split evenly over the work-groups; inside a work-group, every (tile, K-chunk) unit
// goes to sub-group u % 64, and each sub-group streams all of its units back to back with a prefetch
// ring that crosses unit boundaries. Split-K partials are added into SLM accumulators with integer
// atomics: INT32 addition is associative, so the result is bit-identical to any fixed order.
struct Stream {
    W4 m[3];
    int nm;            // matrices
    bool pair;         // tile list g0,u0,g1,u1,... (nm == 2)
    int64_t tiles;     // total tiles over all matrices
    int ksplit;        // K chunks per tile (power of two)
    bool tiled;        // tile-major W4 copy (resident weights) or the checkpoint's row-major layout
    bool cyclic = false; // interleave output tiles across resident work-groups
    int pblock;        // PAIR: tiles per work-group block; a block lists its gate tiles, then its up tiles
};

inline Stream make_stream(const W4* ms, int nm, bool pair) {
    Stream st{};
    st.nm = nm;
    st.pair = pair;
    st.tiles = 0;
    for (int i = 0; i < 3; ++i) st.m[i] = ms[i < nm ? i : 0];
    for (int i = 0; i < nm; ++i) st.tiles += ms[i].n / 16;
    st.ksplit = 1;
    st.tiled = true;
    st.pblock = 0;
    return st;
}

// work-group tile range of a stream
inline void stream_range(const Stream& st, uint32_t wg, uint32_t nw, int64_t& t0, int64_t& t1) {
    int64_t per = (st.tiles + nw - 1) / nw;
    if (st.pair) per += per & 1;  // keep gate/up tile pairs in one work-group
    t0 = sycl::min<int64_t>(st.tiles, int64_t(wg) * per);
    t1 = sycl::min<int64_t>(st.tiles, t0 + per);
}

// global tile -> (matrix index, local tile); selects without dynamic indexing of kernel arguments
inline int stream_which(const Stream& st, int g, int& tile) {
    if (st.pair) { tile = g >> 1; return g & 1; }
    const int a = int(st.m[0].n >> 4), b = a + int(st.m[1].n >> 4);
    if (st.nm < 2 || g < a) { tile = g; return 0; }
    if (st.nm < 3 || g < b) { tile = g - a; return 1; }
    tile = g - b;
    return 2;
}

// W: K32 steps per weight load per lane. Tile-major blocks are already contiguous across the lanes
// (W = 1, 16 B); row-major rows are 2-6 KB apart per lane, so each lane fetches a whole 64 B line
// (W = 4) instead of a quarter line per step.
#ifndef ROW_W
#define ROW_W 4
#endif
template <int VAR, int W, typename TABP, typename ACC>
inline void stream_gemv_impl(sycl::nd_item<1>& it, const int8_t* xq, const Stream& st, int64_t t0_, int64_t t1_,
                             TABP tab, ACC acc) {
    auto sg = it.get_sub_group();
    const int lane = sg.get_local_id()[0], sgi = sg.get_group_id()[0];
    // 32-bit index math throughout; ksplit is a power of two (shift/mask, no division)
    const int K = int(st.m[0].k), kl2 = sycl::ctz(st.ksplit), kmask = st.ksplit - 1;
    const int klen = K >> kl2, steps = klen >> 5, blocks = steps >> 3;  // block = 8 steps = K256
    const int t0 = int(t0_), units = int(t1_ - t0_) << kl2;
    // sub-group sgi takes a contiguous run of units (consecutive K chunks of the same tiles), so each
    // lane reads long sequential runs of its weight row; INT32 atomics make the split order-free
    const int uq = units / MSG, ur = units % MSG;
    const int mine = uq + (sgi < ur ? 1 : 0);
    const int ubeg = sgi * uq + sycl::min(sgi, ur);
    const int total = mine * steps;
    const int8_t* q0 = st.m[0].q; const int8_t* q1 = st.m[1].q; const int8_t* q2 = st.m[2].q;
    const fp8* s0 = st.m[0].s; const fp8* s1 = st.m[1].s; const fp8* s2 = st.m[2].s;
    const bool tiled = st.tiled;
    // tile-major weights (see the W4 layout note): a sub-group's K32 step is one contiguous 256 B block
    auto tile_of = [&](int u, int& which) {
        int tile;
        int g = t0 + (u >> kl2);
        if (st.cyclic) {
            const int local = u >> kl2, nw = it.get_group_range(0), wg = it.get_group(0);
            g = st.pair ? (((local >> 1) * nw + wg) * 2 + (local & 1)) : (local * nw + wg);
        }
        which = stream_which(st, g, tile);
        return int64_t(tile);
    };
#ifdef MONO_DECODE_XPU_DG2
    auto wptr = [&](int lu, int ls, int h) {
        const int u = ubeg + lu;
        int which;
        const int64_t tile = tile_of(u, which);
        const int kk = (u & kmask) * klen + ls * 32;
        const int8_t* q = which == 0 ? q0 : (which == 1 ? q1 : q2);
        const int col = lane + h * 8;
        return reinterpret_cast<const uint32_t*>(tiled ? q + ((tile * (K / 32) + kk / 32) * 16 + col) * 16
                                                       : q + (tile * 16 + col) * (K / 2) + kk / 2);
    };
    auto sptr = [&](int su, int sb, int h) {
        const int u = ubeg + su;
        int which;
        const int64_t tile = tile_of(u, which);
        const int kk = (u & kmask) * klen + sb * 256;
        const fp8* s = which == 0 ? s0 : (which == 1 ? s1 : s2);
        const int col = lane + h * 8;
        return reinterpret_cast<const uint32_t*>(tiled ? s + ((tile * (K / 256) + kk / 256) * 16 + col) * 16
                                                       : s + (tile * 16 + col) * (K / 16) + kk / 16);
    };
    constexpr int PF = 4;
    constexpr int NS = PF / W > 1 ? PF / W : 2;
    sycl::vec<uint32_t, 4 * W> ring[2][NS];
    sycl::vec<uint32_t, 4> scur[2], snxt[2];
    int lu = 0, ls = 0, su = 0, sb = 0;
    auto advance_w = [&]() { ls += W; if (ls == steps) { ls = 0; ++lu; } };
    auto advance_s = [&]() { if (++sb == blocks) { sb = 0; ++su; } };
#pragma unroll
    for (int p = 0; p < NS; ++p)
        if (p * W < total) {
            ring[0][p].load(0, gptr(wptr(lu, ls, 0)));
            ring[1][p].load(0, gptr(wptr(lu, ls, 1)));
            advance_w();
        }
    if (total > 0) {
        snxt[0].load(0, gptr(sptr(su, sb, 0)));
        snxt[1].load(0, gptr(sptr(su, sb, 1)));
        advance_s();
    }
    jm::joint_matrix<sycl::sub_group, int8_t, jm::use::a, 8, 32, jm::layout::row_major> a;
    jm::joint_matrix<sycl::sub_group, int8_t, jm::use::b, 32, 8, jm::layout::ext_intel_packed> b;
    jm::joint_matrix<sycl::sub_group, int32_t, jm::use::accumulator, 8, 8> c[2];
    jm::joint_matrix_fill(sg, c[0], 0);
    jm::joint_matrix_fill(sg, c[1], 0);
    int cu = 0, cs = 0;
    for (int i0 = 0; i0 < total; i0 += 8) {
        scur[0] = snxt[0];
        scur[1] = snxt[1];
        if (i0 + 8 < total) {
            snxt[0].load(0, gptr(sptr(su, sb, 0)));
            snxt[1].load(0, gptr(sptr(su, sb, 1)));
            advance_s();
        }
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int i = i0 + p;
            const int slot = (p / W) % NS, sub = p % W;
            sycl::vec<uint32_t, 4> pk[2];
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int w = 0; w < 4; ++w) pk[h][w] = ring[h][slot][4 * sub + w];
            if (sub == W - 1 && i + 1 + (NS - 1) * W < total) {
                ring[0][slot].load(0, gptr(wptr(lu, ls, 0)));
                ring[1][slot].load(0, gptr(wptr(lu, ls, 1)));
                advance_w();
            }
            const int u = ubeg + cu;
            const int kk = (u & kmask) * klen + cs * 32;
            jm::joint_matrix_load(sg, a, gptr(xq + kk), K);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t sc = (scur[h][p >> 1] >> (16 * (p & 1))) & 0xFFFFu;
                const uint32_t ba = (sc & 0xFFu) << 8, bb = (sc >> 8) << 8;
                uint32_t d[8];
                if constexpr (VAR == 1) {
#pragma unroll
                    for (int wi = 0; wi < 4; ++wi) { d[2 * wi] = pk[h][wi] ^ ba; d[2 * wi + 1] = pk[h][wi] ^ bb; }
                } else {
#pragma unroll
                    for (int wi = 0; wi < 4; ++wi) {
                        const uint32_t word = pk[h][wi], base = wi < 2 ? ba : bb;
                        d[2 * wi] = uint32_t(tab[base | (word & 0xFFu)]) | (uint32_t(tab[base | ((word >> 8) & 0xFFu)]) << 16);
                        d[2 * wi + 1] = uint32_t(tab[base | ((word >> 16) & 0xFFu)]) | (uint32_t(tab[base | (word >> 24)]) << 16);
                    }
                }
                {
                    auto wd = sycl::ext::oneapi::detail::get_wi_data(sg, b);
#pragma unroll
                    for (int j = 0; j < 32; ++j)
                        wd[j] = static_cast<int8_t>((d[j >> 2] >> (8 * (j & 3))) & 0xFF);
                }
                jm::joint_matrix_mad(sg, c[h], a, b, c[h]);
            }
            if (++cs == steps) {
                cs = 0; ++cu;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int base = (u >> kl2) * 128 + lane + 8 * h;
                    auto wc = sycl::ext::oneapi::detail::get_wi_data(sg, c[h]);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                         sycl::access::address_space::local_space> ar(acc[base + 16 * j]);
                        ar.fetch_add(int32_t(wc[j]));
                    }
                    jm::joint_matrix_fill(sg, c[h], 0);
                }
            }
        }
    }
#else
    auto wptr = [&](int lu, int ls) {
        const int u = ubeg + lu;
        int which;
        const int64_t tile = tile_of(u, which);
        const int kk = (u & kmask) * klen + ls * 32;
        const int8_t* q = which == 0 ? q0 : (which == 1 ? q1 : q2);
        return reinterpret_cast<const uint32_t*>(tiled ? q + ((tile * (K / 32) + kk / 32) * 16 + lane) * 16
                                                       : q + (tile * 16 + lane) * (K / 2) + kk / 2);
    };
    auto sptr = [&](int su, int sb) {  // 16 B = scale pairs of one block (8 steps)
        const int u = ubeg + su;
        int which;
        const int64_t tile = tile_of(u, which);
        const int kk = (u & kmask) * klen + sb * 256;
        const fp8* s = which == 0 ? s0 : (which == 1 ? s1 : s2);
        return reinterpret_cast<const uint32_t*>(tiled ? s + ((tile * (K / 256) + kk / 256) * 16 + lane) * 16
                                                       : s + (tile * 16 + lane) * (K / 16) + kk / 16);
    };
    constexpr int PF = 4;                 // steps of weights in flight
    constexpr int NS = PF / W > 1 ? PF / W : 2;  // ring slots of W steps each
    sycl::vec<uint32_t, 4 * W> ring[NS];
    sycl::vec<uint32_t, 4> scur, snxt;
    int lu = 0, ls = 0, su = 0, sb = 0;
    auto advance_w = [&]() { ls += W; if (ls == steps) { ls = 0; ++lu; } };
    auto advance_s = [&]() { if (++sb == blocks) { sb = 0; ++su; } };
#pragma unroll
    for (int p = 0; p < NS; ++p)
        if (p * W < total) { ring[p].load(0, gptr(wptr(lu, ls))); advance_w(); }
    if (total > 0) { snxt.load(0, gptr(sptr(su, sb))); advance_s(); }
    jm::joint_matrix<sycl::sub_group, int8_t, jm::use::a, 8, 32, jm::layout::row_major> a;
    jm::joint_matrix<sycl::sub_group, int8_t, jm::use::b, 32, 16, jm::layout::ext_intel_packed> b;
    jm::joint_matrix<sycl::sub_group, int32_t, jm::use::accumulator, 8, 16> c;
    jm::joint_matrix_fill(sg, c, 0);
    int cu = 0, cs = 0;
    for (int i0 = 0; i0 < total; i0 += 8) {
        scur = snxt;
        if (i0 + 8 < total) { snxt.load(0, gptr(sptr(su, sb))); advance_s(); }
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int i = i0 + p;
            const int slot = (p / W) % NS, sub = p % W;
            sycl::vec<uint32_t, 4> pk;
#pragma unroll
            for (int w = 0; w < 4; ++w) pk[w] = ring[slot][4 * sub + w];
            if (sub == W - 1 && i + 1 + (NS - 1) * W < total) { ring[slot].load(0, gptr(wptr(lu, ls))); advance_w(); }
            const uint32_t sc = (scur[p >> 1] >> (16 * (p & 1))) & 0xFFFFu;
            const int u = ubeg + cu;
            const int kk = (u & kmask) * klen + cs * 32;
            jm::joint_matrix_load(sg, a, gptr(xq + kk), K);
            const uint32_t ba = (sc & 0xFFu) << 8, bb = (sc >> 8) << 8;
            uint32_t d[8];
            if constexpr (VAR == 1) {
#pragma unroll
                for (int wi = 0; wi < 4; ++wi) { d[2 * wi] = pk[wi] ^ ba; d[2 * wi + 1] = pk[wi] ^ bb; }
            } else
#pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                const uint32_t word = pk[wi], base = wi < 2 ? ba : bb;
                d[2 * wi] = uint32_t(tab[base | (word & 0xFFu)]) | (uint32_t(tab[base | ((word >> 8) & 0xFFu)]) << 16);
                d[2 * wi + 1] = uint32_t(tab[base | ((word >> 16) & 0xFFu)]) | (uint32_t(tab[base | (word >> 24)]) << 16);
            }
            int e = 0;
            jm::joint_matrix_apply(sg, b, [&](int8_t& v) {
                const int j = e++;
                v = static_cast<int8_t>((d[j >> 2] >> (8 * (j & 3))) & 0xFF);
            });
            jm::joint_matrix_mad(sg, c, a, b, c);
            if (++cs == steps) {
                cs = 0; ++cu;
                // accumulator fragment: element j of a lane is row j, column = lane
                const int base = (u >> kl2) * 128 + lane;
                int j = 0;
                jm::joint_matrix_apply(sg, c, [&](int32_t& v) {
                    sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space> ar(acc[base + 16 * j]);
                    ar.fetch_add(v);
                    ++j;
                });
                jm::joint_matrix_fill(sg, c, 0);
            }
        }
    }
#endif
}

template <int VAR = 0, typename TABP, typename ACC>
inline void stream_gemv(sycl::nd_item<1>& it, const int8_t* xq, const Stream& st, int64_t t0_, int64_t t1_,
                        TABP tab, ACC acc) {
    if (st.tiled) stream_gemv_impl<VAR, 1>(it, xq, st, t0_, t1_, tab, acc);
    else stream_gemv_impl<VAR, ROW_W>(it, xq, st, t0_, t1_, tab, acc);
}

#ifdef MONO_DECODE_XPU_DG2
// DG2 high-bandwidth Split-8/16 MultiN-2 DPAS GEMV helpers (no register spill, no lacc atomics).
// Launch geometry: nd_range<1>(tiles * Split * 8, Split * 8) with reqd_sub_group_size(8), SLM partials(Split * 128).
// Each work-group computes 16 output columns (2 x 8-col DPAS tiles) for up to 8 rows, sharing
// one joint_matrix A load across both 8-col tiles and decoding W4 nibbles via an in-SLM cb_pair[256] LUT
// overlaid onto partials[0..511] during the K-loop (zero extra SLM, zero global pair-table gathers).
template <int VAR, typename SG, typename JM_A, typename JM_B, typename JM_C>
inline void dpas_decode_and_mad(SG& sg, JM_A& a, JM_B (&b)[2], JM_C (&c)[2],
                                const sycl::vec<uint32_t, 4>& pk0, uint16_t sc0,
                                const sycl::vec<uint32_t, 4>& pk1, uint16_t sc1,
                                sycl::multi_ptr<const sycl::float2, sycl::access::address_space::local_space,
                                                sycl::access::decorated::no> cb_pair) {
    if constexpr (VAR == 1) {
        uint32_t d[2][8];
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const auto& pk = hh == 0 ? pk0 : pk1;
            const uint16_t sc16 = hh == 0 ? sc0 : sc1;
            const uint32_t ba = (uint32_t(sc16) & 0xFFu) << 8;
            const uint32_t bb = uint32_t(sc16) & 0xFF00u;
#pragma unroll
            for (int wi = 0; wi < 4; ++wi) { d[hh][2 * wi] = pk[wi] ^ ba; d[hh][2 * wi + 1] = pk[wi] ^ bb; }
        }
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            auto wd = sycl::ext::oneapi::detail::get_wi_data(sg, b[hh]);
#pragma unroll
            for (int i = 0; i < 32; ++i)
                wd[i] = static_cast<int8_t>((d[hh][i >> 2] >> (8 * (i & 3))) & 0xFF);
            jm::joint_matrix_mad(sg, c[hh], a, b[hh], c[hh]);
        }
    } else {
        auto wd = sycl::ext::oneapi::detail::get_wi_data(sg, b[0]);
        auto run_tile = [&](JM_C& c_tile, const sycl::vec<uint32_t, 4>& pk, uint16_t sc16) {
            const float s_lo = fp8_u7_to_f32_nan0(uint32_t(sc16) & 0xFFu);
            const float s_hi = fp8_u7_to_f32_nan0(uint32_t(sc16) >> 8);
#pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                const uint32_t word = pk[wi];
                const float sc = wi < 2 ? s_lo : s_hi;
                const auto p0 = cb_pair[word & 0xFFu];
                const auto p1 = cb_pair[(word >> 8) & 0xFFu];
                const auto p2 = cb_pair[(word >> 16) & 0xFFu];
                const auto p3 = cb_pair[word >> 24];
                const uint32_t w0 = pair_code_fast(p0.x(), sc) | (pair_code_fast(p0.y(), sc) << 8) |
                                    (pair_code_fast(p1.x(), sc) << 16) | (pair_code_fast(p1.y(), sc) << 24);
                const uint32_t w1 = pair_code_fast(p2.x(), sc) | (pair_code_fast(p2.y(), sc) << 8) |
                                    (pair_code_fast(p3.x(), sc) << 16) | (pair_code_fast(p3.y(), sc) << 24);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    wd[8 * wi + j] = static_cast<int8_t>((w0 >> (8 * j)) & 0xFF);
                    wd[8 * wi + 4 + j] = static_cast<int8_t>((w1 >> (8 * j)) & 0xFF);
                }
            }
            jm::joint_matrix_mad(sg, c_tile, a, b[0], c_tile);
        };
        run_tile(c[0], pk0, sc0);
        run_tile(c[1], pk1, sc1);
    }
}

template <int VAR = 0, int Split = 8, typename EmitFn>
inline void dpas_gemv_stream(sycl::nd_item<1>& it, const int8_t* xq, const Stream& st, GPtrU16 tab,
                             sycl::multi_ptr<int32_t, sycl::access::address_space::local_space,
                                             sycl::access::decorated::no> partials,
                             int64_t R, EmitFn&& emit) {
    (void)tab;
    auto sg = it.get_sub_group();
    const int tid = it.get_local_id(0);
    const int split = tid >> 3;
    const int lane = tid & 7;
    const int tg = int(it.get_group(0));
    int tile = 0;
    const int m = stream_which(st, tg, tile);
    const W4& wm = st.m[m];
    const int K = int(wm.k);
    const int gpr = K >> 4;
    const int8_t* wq = wm.q;
    const fp8* ws = wm.s;
    const bool tiled = st.tiled;

    auto cb_pair = lptr(reinterpret_cast<const sycl::float2*>(partials.get()));
    if constexpr (VAR != 1) {
        auto dst = lptr(reinterpret_cast<sycl::float2*>(partials.get()));
        for (int i = tid; i < 256; i += Split * 8)
            dst[i] = sycl::float2(wm.cb[i & 15], wm.cb[i >> 4]);
        sycl::group_barrier(it.get_group());
    }

    jm::joint_matrix<sycl::sub_group, int8_t, jm::use::a, 8, 32, jm::layout::row_major> a;
    jm::joint_matrix<sycl::sub_group, int8_t, jm::use::b, 32, 8, jm::layout::ext_intel_packed> b[2];
    jm::joint_matrix<sycl::sub_group, int32_t, jm::use::accumulator, 8, 8> c[2];
    jm::joint_matrix_fill(sg, c[0], 0);
    jm::joint_matrix_fill(sg, c[1], 0);

    // Hoist A64 weight & scale base pointers and constant loop strides outside the K-loop.
    static_assert(Split % 8 == 0, "Split must be a multiple of 8 for constant tiled scale stride");
    const int64_t c16_0 = lane;
    const int64_t c16_1 = 8 + lane;
    const int64_t col0 = int64_t(tile) * 16 + c16_0;
    const int64_t col1 = col0 + 8;
    const int64_t pk_step = tiled ? int64_t(Split) * 256 : int64_t(Split) * 16;
    const int64_t sc_step = tiled ? int64_t(Split >> 3) * 256 : int64_t(Split) * 2;
    const int8_t* p0 = wq + (tiled ? ((int64_t(tile) * (K >> 5) + split) * 16 + c16_0) * 16
                                   : col0 * (K >> 1) + int64_t(split) * 16);
    const int8_t* p1 = wq + (tiled ? ((int64_t(tile) * (K >> 5) + split) * 16 + c16_1) * 16
                                   : col1 * (K >> 1) + int64_t(split) * 16);
    const fp8* s0 = ws + (tiled ? ((int64_t(tile) * (K >> 8) + (split >> 3)) * 16 + c16_0) * 16 + ((split & 7) * 2)
                                : col0 * gpr + int64_t(split) * 2);
    const fp8* s1 = ws + (tiled ? ((int64_t(tile) * (K >> 8) + (split >> 3)) * 16 + c16_1) * 16 + ((split & 7) * 2)
                                : col1 * gpr + int64_t(split) * 2);
    auto load_pk = [](const int8_t* p) {
        sycl::vec<uint32_t, 4> pk;
        pk.load(0, gptr(reinterpret_cast<const uint32_t*>(p)));
        return pk;
    };

    sycl::vec<uint32_t, 4> next[2];
    uint16_t next_sc[2] = {0, 0};
    int k = split * 32;
    if (k < K) {
        next[0] = load_pk(p0);
        next[1] = load_pk(p1);
        next_sc[0] = *reinterpret_cast<const uint16_t*>(s0);
        next_sc[1] = *reinterpret_cast<const uint16_t*>(s1);
    }
    for (; k < K; k += Split * 32) {
        const auto pk0 = next[0], pk1 = next[1];
        const uint16_t sc0 = next_sc[0], sc1 = next_sc[1];
        const int nk = k + Split * 32;
        if (nk < K) {
            p0 += pk_step;
            p1 += pk_step;
            s0 += sc_step;
            s1 += sc_step;
            next[0] = load_pk(p0);
            next[1] = load_pk(p1);
            next_sc[0] = *reinterpret_cast<const uint16_t*>(s0);
            next_sc[1] = *reinterpret_cast<const uint16_t*>(s1);
        }
        jm::joint_matrix_load(sg, a, gptr(xq + k), K);
        dpas_decode_and_mad<VAR>(sg, a, b, c, pk0, sc0, pk1, sc1, cb_pair);
    }
    if constexpr (VAR != 1) sycl::group_barrier(it.get_group());
    jm::joint_matrix_store(sg, c[0], partials + (split * 2 + 0) * 64, 8, jm::layout::row_major);
    jm::joint_matrix_store(sg, c[1], partials + (split * 2 + 1) * 64, 8, jm::layout::row_major);
    sycl::group_barrier(it.get_group());
    for (int i = tid; i < 128; i += Split * 8) {
        const int r = i >> 4;
        if (r >= R) continue;
        const int coff = i & 15, hh = coff >> 3, l = coff & 7;
        const int64_t n = int64_t(tile) * 16 + coff;
        uint32_t sum = 0;
#pragma unroll
        for (int s = 0; s < Split; ++s) sum += static_cast<uint32_t>(partials[(s * 2 + hh) * 64 + r * 8 + l]);
        emit(m, r, n, sycl::bit_cast<int32_t>(sum));
    }
}

// Paired gate+up helper: nd_range<1>((N1 / 8) * 64, 64), SLM partials(1024).
// Work-group tg computes 8 columns of G (hh=0) and 8 columns of U (hh=1) with one shared A load.
template <int VAR = 0, typename EmitFn>
inline void dpas_gemv_pair(sycl::nd_item<1>& it, const int8_t* xq, const W4& G, const W4& U, bool tiled,
                           GPtrU16 tab,
                           sycl::multi_ptr<int32_t, sycl::access::address_space::local_space,
                                           sycl::access::decorated::no> partials,
                           int64_t R, EmitFn&& emit) {
    (void)tab;
    auto sg = it.get_sub_group();
    const int tid = it.get_local_id(0);
    const int split = tid >> 3;
    const int lane = tid & 7;
    const int64_t tg = it.get_group(0);
    const int64_t col = tg * 8 + lane;
    const int64_t t16 = col >> 4, c16 = col & 15;
    const int K = int(G.k);
    const int gpr = K >> 4;

    auto cb_pair = lptr(reinterpret_cast<const sycl::float2*>(partials.get()));
    if constexpr (VAR != 1) {
        auto dst = lptr(reinterpret_cast<sycl::float2*>(partials.get()));
        for (int i = tid; i < 256; i += 64)
            dst[i] = sycl::float2(G.cb[i & 15], G.cb[i >> 4]);
        sycl::group_barrier(it.get_group());
    }

    jm::joint_matrix<sycl::sub_group, int8_t, jm::use::a, 8, 32, jm::layout::row_major> a;
    jm::joint_matrix<sycl::sub_group, int8_t, jm::use::b, 32, 8, jm::layout::ext_intel_packed> b[2];
    jm::joint_matrix<sycl::sub_group, int32_t, jm::use::accumulator, 8, 8> c[2];
    jm::joint_matrix_fill(sg, c[0], 0);
    jm::joint_matrix_fill(sg, c[1], 0);

    // Hoist A64 weight & scale base pointers and constant loop strides outside the K-loop.
    // Split = 8: k advances by 256 -> (k >> 5) advances by 8 -> tiled pk_step = 8 * 256 = 2048 B.
    const int64_t pk_off0 = tiled ? ((t16 * (K >> 5) + split) * 16 + c16) * 16
                                  : col * (K >> 1) + int64_t(split) * 16;
    const int64_t sc_off0 = tiled ? ((t16 * (K >> 8)) * 16 + c16) * 16 + split * 2
                                  : col * gpr + int64_t(split) * 2;
    const int64_t pk_step = tiled ? 2048 : 128;
    const int64_t sc_step = tiled ? 256 : 16;
    const int8_t* p0 = G.q + pk_off0;
    const int8_t* p1 = U.q + pk_off0;
    const fp8* s0 = G.s + sc_off0;
    const fp8* s1 = U.s + sc_off0;
    auto load_pk = [](const int8_t* p) {
        sycl::vec<uint32_t, 4> pk;
        pk.load(0, gptr(reinterpret_cast<const uint32_t*>(p)));
        return pk;
    };

    sycl::vec<uint32_t, 4> next[2];
    uint16_t next_sc[2] = {0, 0};
    int k = split * 32;
    if (k < K) {
        next[0] = load_pk(p0);
        next[1] = load_pk(p1);
        next_sc[0] = *reinterpret_cast<const uint16_t*>(s0);
        next_sc[1] = *reinterpret_cast<const uint16_t*>(s1);
    }
    for (; k < K; k += 256) {
        const auto pk0 = next[0], pk1 = next[1];
        const uint16_t sc0 = next_sc[0], sc1 = next_sc[1];
        const int nk = k + 256;
        if (nk < K) {
            p0 += pk_step;
            p1 += pk_step;
            s0 += sc_step;
            s1 += sc_step;
            next[0] = load_pk(p0);
            next[1] = load_pk(p1);
            next_sc[0] = *reinterpret_cast<const uint16_t*>(s0);
            next_sc[1] = *reinterpret_cast<const uint16_t*>(s1);
        }
        jm::joint_matrix_load(sg, a, gptr(xq + k), K);
        dpas_decode_and_mad<VAR>(sg, a, b, c, pk0, sc0, pk1, sc1, cb_pair);
    }
    if constexpr (VAR != 1) sycl::group_barrier(it.get_group());
    jm::joint_matrix_store(sg, c[0], partials + (split * 2 + 0) * 64, 8, jm::layout::row_major);
    jm::joint_matrix_store(sg, c[1], partials + (split * 2 + 1) * 64, 8, jm::layout::row_major);
    sycl::group_barrier(it.get_group());
    const int r = tid >> 3, l = tid & 7;
    if (r < R) {
        const int64_t n = tg * 8 + l;
        uint32_t sum_g = 0, sum_u = 0;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            sum_g += static_cast<uint32_t>(partials[(s * 2 + 0) * 64 + r * 8 + l]);
            sum_u += static_cast<uint32_t>(partials[(s * 2 + 1) * 64 + r * 8 + l]);
        }
        emit(r, n, sycl::bit_cast<int32_t>(sum_g), sycl::bit_cast<int32_t>(sum_u));
    }
}
#endif

// Warm the L2 with the first `budget` bytes of this work-group's share of a coming GEMV phase, so
// phases that leave the memory system idle (row-wise rot_quant, the GDN core) overlap the next
// phase's weight stream. Tiles are prefetched in the order the engine will consume them.
inline void prefetch_stream(sycl::nd_item<1>& it, const Stream& st, uint32_t wg, uint32_t nw, int64_t budget) {
    namespace syclex = sycl::ext::oneapi::experimental;
    int64_t t0, t1;
    stream_range(st, wg, nw, t0, t1);
    const int t = it.get_local_id(0);
    const int64_t K = st.m[0].k, wbytes = 16 * K / 2, sbytes = 16 * K / 16;
    int64_t used = 0;
    for (int64_t g = t0; g < t1 && used < budget; ++g, used += wbytes + sbytes) {
        int tile;
        const int m = stream_which(st, int(g), tile);
        const int8_t* q = m == 0 ? st.m[0].q : (m == 1 ? st.m[1].q : st.m[2].q);
        const fp8* s = m == 0 ? st.m[0].s : (m == 1 ? st.m[1].s : st.m[2].s);
        char* wp = const_cast<char*>(reinterpret_cast<const char*>(q + int64_t(tile) * 16 * (K / 2)));
        char* sp = const_cast<char*>(reinterpret_cast<const char*>(s + int64_t(tile) * 16 * (K / 16)));
        for (int64_t off = int64_t(t) * 64; off < wbytes; off += int64_t(MWG) * 64)
            syclex::prefetch(wp + off, syclex::properties{syclex::prefetch_hint_L2});
        for (int64_t off = int64_t(t) * 64; off < sbytes; off += int64_t(MWG) * 64)
            syclex::prefetch(sp + off, syclex::properties{syclex::prefetch_hint_L2});
    }
}

// host: fix the work-group split of a stream (PAIR streams need it in stream_which)
inline void stream_finalize(Stream& st, uint32_t nw) {
    int64_t per = (st.tiles + nw - 1) / nw;
    if (st.pair) per += per & 1;
    st.pblock = st.pair ? int(per) : 0;
}

// host: K-split that minimises the busiest sub-group's step count
inline int choose_ksplit(int64_t tiles_per_wg, int64_t K) {
    int best = 1;
    int64_t cost = -1;
    for (int ks = 1; ks <= 16; ks *= 2) {
        if ((K / ks) % 256) break;  // whole K256 scale blocks per unit
        const int64_t c = ((tiles_per_wg * ks + MSG - 1) / MSG) * (K / ks / 32) + ks;  // + small per-unit cost
        if (cost < 0 || c < cost) { cost = c; best = ks; }
    }
    return best;
}

// rot_quant of one row (see act_prep.sycl), done by one work-group into q[row], s[row]
template <bool CompactH = false, typename RED>
inline void rot_quant_row(sycl::nd_item<1>& it, const bf16* x, const bf16* h, int8_t* q, float* s, int64_t K,
                          LPtrF xr, RED& red) {
    auto sg = it.get_sub_group();
    const int t = it.get_local_id(0), sgi = sg.get_group_id()[0];
#ifdef MONO_DECODE_XPU_DG2
    constexpr int TILE_N = 8;
    const int64_t tiles = (K / GS / 8) * (GS / TILE_N);
    if constexpr (CompactH) {
        jm::joint_matrix<sycl::sub_group, bf16, jm::use::b, 16, 8, jm::layout::row_major> bp_lo, bp_hi, bm_lo, bm_hi;
        jm::joint_matrix_load(sg, bp_lo, gptr(h), 16);
        jm::joint_matrix_load(sg, bp_hi, gptr(h + 8), 16);
        jm::joint_matrix_load(sg, bm_lo, gptr(h + 256), 16);
        jm::joint_matrix_load(sg, bm_hi, gptr(h + 256 + 8), 16);
        for (int64_t tile = sgi; tile < tiles; tile += MSG) {
            const int64_t gb = tile / (GS / TILE_N);
            const int64_t cb = tile % (GS / TILE_N);
            const bool hi = (cb & 1) != 0;
            constexpr int KB = 4;  // KB=8 spills ~96 regs/thread on DG2; KB=4 is spill-free
            jm::joint_matrix<sycl::sub_group, bf16, jm::use::a, 8, 16, jm::layout::row_major> a[KB];
            jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 8> c;
            jm::joint_matrix_fill(sg, c, 0.f);
            for (int k0 = 0; k0 < GS; k0 += 16 * KB) {
#pragma unroll
                for (int u = 0; u < KB; ++u)
                    jm::joint_matrix_load(sg, a[u], gptr(x + gb * 8 * GS + k0 + 16 * u), GS);
#pragma unroll
                for (int u = 0; u < KB; ++u) {
                    const uint32_t digit_xor = uint32_t((k0 / 16 + u) ^ (cb >> 1));
                    const bool neg = (sycl::popcount(digit_xor & (digit_xor >> 1) & 0x5u) & 1) != 0;
                    if (hi)
                        jm::joint_matrix_mad(sg, c, a[u], neg ? bm_hi : bp_hi, c);
                    else
                        jm::joint_matrix_mad(sg, c, a[u], neg ? bm_lo : bp_lo, c);
                }
            }
            jm::joint_matrix_store(sg, c, xr + (gb * 8 * GS + cb * TILE_N), GS, jm::layout::row_major);
        }
    } else {
        for (int64_t tile = sgi; tile < tiles; tile += MSG) {
            const int64_t gb = tile / (GS / TILE_N);
            const int64_t cb = tile % (GS / TILE_N);
            constexpr int KB = 4;
            jm::joint_matrix<sycl::sub_group, bf16, jm::use::a, 8, 16, jm::layout::row_major> a[KB];
            jm::joint_matrix<sycl::sub_group, bf16, jm::use::b, 16, 8, jm::layout::row_major> b[KB];
            jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 8> c;
            jm::joint_matrix_fill(sg, c, 0.f);
            for (int k0 = 0; k0 < GS; k0 += 16 * KB) {
#pragma unroll
                for (int u = 0; u < KB; ++u) {
                    jm::joint_matrix_load(sg, a[u], gptr(x + gb * 8 * GS + k0 + 16 * u), GS);
                    jm::joint_matrix_load(sg, b[u], gptr(h + (k0 + 16 * u) * GS + cb * TILE_N), GS);
                }
#pragma unroll
                for (int u = 0; u < KB; ++u) jm::joint_matrix_mad(sg, c, a[u], b[u], c);
            }
            jm::joint_matrix_store(sg, c, xr + (gb * 8 * GS + cb * TILE_N), GS, jm::layout::row_major);
        }
    }
#else
    const int64_t tiles = (K / GS / 8) * (GS / 16);
    if constexpr (CompactH) {
        // H256 block (kh,ch) equals +/- its low 16x16 tile, selected by the regular H4 Kronecker sign.
        // Compact storage supplies those exact two BF16 tiles; the original DPAS order is kept.
        jm::joint_matrix<sycl::sub_group, bf16, jm::use::b, 16, 16, jm::layout::row_major> bp, bm;
        jm::joint_matrix_load(sg, bp, gptr(h), 16);
        jm::joint_matrix_load(sg, bm, gptr(h + 256), 16);
        for (int64_t tile = sgi; tile < tiles; tile += MSG) {
            const int64_t gb = tile / (GS / 16);
            const int cb = tile % (GS / 16);
            constexpr int KB = 8;
            jm::joint_matrix<sycl::sub_group, bf16, jm::use::a, 8, 16, jm::layout::row_major> a[KB];
            jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16> c;
            jm::joint_matrix_fill(sg, c, 0.f);
            for (int k0 = 0; k0 < GS; k0 += 16 * KB) {
#pragma unroll
                for (int u = 0; u < KB; ++u)
                    jm::joint_matrix_load(sg, a[u], gptr(x + gb * 8 * GS + k0 + 16 * u), GS);
#pragma unroll
                for (int u = 0; u < KB; ++u) {
                    const uint32_t digit_xor = uint32_t((k0 / 16 + u) ^ cb);
                    if (sycl::popcount(digit_xor & (digit_xor >> 1) & 0x5u) & 1)
                        jm::joint_matrix_mad(sg, c, a[u], bm, c);
                    else
                        jm::joint_matrix_mad(sg, c, a[u], bp, c);
                }
            }
            jm::joint_matrix_store(sg, c, xr + (gb * 8 * GS + cb * 16), GS, jm::layout::row_major);
        }
    } else {
    for (int64_t tile = sgi; tile < tiles; tile += MSG) {
        const int64_t gb = tile / (GS / 16);
        const int cb = tile % (GS / 16);
        constexpr int KB = 4;  // k-steps whose loads are in flight together (a load-mad chain of 16 round trips)
        jm::joint_matrix<sycl::sub_group, bf16, jm::use::a, 8, 16, jm::layout::row_major> a[KB];
        jm::joint_matrix<sycl::sub_group, bf16, jm::use::b, 16, 16, jm::layout::row_major> b[KB];
        jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16> c;
        jm::joint_matrix_fill(sg, c, 0.f);
        for (int k0 = 0; k0 < GS; k0 += 16 * KB) {
#pragma unroll
            for (int u = 0; u < KB; ++u) {
                jm::joint_matrix_load(sg, a[u], gptr(x + gb * 8 * GS + k0 + 16 * u), GS);
                jm::joint_matrix_load(sg, b[u], gptr(h + (k0 + 16 * u) * GS + cb * 16), GS);
            }
#pragma unroll
            for (int u = 0; u < KB; ++u) jm::joint_matrix_mad(sg, c, a[u], b[u], c);
        }
        jm::joint_matrix_store(
            sg, c,
            xr + (gb * 8 * GS + cb * 16), GS, jm::layout::row_major);
    }
    }
#endif
    sycl::group_barrier(it.get_group());
    float amax = 0.f;
    for (int64_t i = t; i < K; i += MWG) {
        const float v = static_cast<float>(static_cast<bf16>(xr[i]));
        xr[i] = v;
        amax = sycl::fmax(amax, sycl::fabs(v));
    }
    const float m = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
    if (sg.get_local_id()[0] == 0) red[sgi] = m;
    sycl::group_barrier(it.get_group());
    float rmax = 0.f;
#pragma unroll
    for (int i = 0; i < MSG; ++i) rmax = sycl::fmax(rmax, red[i]);
    const float sv = sycl::fmax(rmax / 127.0f, 1e-30f);
    if (t == 0) *s = sv;
    bf16 sb = static_cast<bf16>(sv);
    if (static_cast<float>(sb) == 0.f) sb = sycl::bit_cast<bf16>(uint16_t(0x0080));
    const float sbf = static_cast<float>(sb);
    for (int64_t i = t; i < K; i += MWG) {
        const float d = static_cast<float>(static_cast<bf16>(xr[i] / sbf));
        q[i] = static_cast<int8_t>(sycl::clamp(sycl::rint(d), -128.f, 127.f));
    }
    sycl::group_barrier(it.get_group());
}

// codebook in SLM addressed through the accessor (local address space): a generic pointer
// makes every lookup an address-space-resolved access, which was the decode bottleneck
struct SlmCb {
    sycl::local_accessor<float, 1> acc;
    int off;
    float operator[](int i) const { return acc[off + i]; }
};

// OmniXPU rms_norm_kernel<bf16, GS=32, BS=64> for one H = 4096 row by one work-group, bit-exact:
// ESIMD thread et (32 of them) owns blocks 2et, 2et+1 of 64 lanes: acc = fma(x1, x1, x0 * x0) per lane,
// halving-tree sum over the 64 lanes, * 2^-12, halving-tree sum over the 32 threads, + eps, math.rsqt,
// out = bf16((x * scale) * w). red: >= 1056 local floats.
inline void rms_norm_row(sycl::nd_item<1>& it, const bf16* x, const bf16* w, bf16* out, float eps,
                         sycl::multi_ptr<float, sycl::access::address_space::local_space, sycl::access::decorated::no> red) {
#pragma clang fp contract(off)
    auto sg = it.get_sub_group();
    const int t = it.get_local_id(0), lane = sg.get_local_id()[0], sgi = sg.get_group_id()[0];
    float wv[4096 / MWG];  // the (cold) weight is requested before the reductions
#pragma unroll
    for (int k = 0; k < 4096 / MWG; ++k) wv[k] = static_cast<float>(w[t + k * MWG]);
#ifdef MONO_DECODE_XPU_DG2
    const int j0 = t & 31;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int et = pass * 16 + (t >> 5);
        float v[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int j = j0 + 32 * h;
            const float x0 = static_cast<float>(x[(2 * et) * 64 + j]);
            const float x1 = static_cast<float>(x[(2 * et + 1) * 64 + j]);
            const float p = x0 * x0;
            v[h] = sycl::fma(x1, x1, p);
        }
        red[et * 32 + j0] = v[0] + v[1];
    }
    sycl::group_barrier(it.get_group());
    if (sgi < 32) {
        const float a0 = red[sgi * 32 + lane] + red[sgi * 32 + lane + 16];
        const float a1 = red[sgi * 32 + lane + 8] + red[sgi * 32 + lane + 24];
        float a = a0 + a1;
        a = a + sycl::shift_group_left(sg, a, 4);
        a = a + sycl::shift_group_left(sg, a, 2);
        a = a + sycl::shift_group_left(sg, a, 1);
        if (lane == 0) red[1024 + sgi] = a * 0.000244140625f;
    }
    sycl::group_barrier(it.get_group());
    if (sgi == 0) {
        const float a0 = red[1024 + lane] + red[1024 + lane + 16];
        const float a1 = red[1024 + lane + 8] + red[1024 + lane + 24];
        float a = a0 + a1;
        a = a + sycl::shift_group_left(sg, a, 4);
        a = a + sycl::shift_group_left(sg, a, 2);
        a = a + sycl::shift_group_left(sg, a, 1);
        const float scale = hw_rsqrt(sycl::group_broadcast(sg, a, 0) + eps);
        if (lane == 0) red[1056 - 1] = scale;
    }
#else
    const int et = t >> 5, j0 = t & 31;
    float v[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int j = j0 + 32 * h;
        const float x0 = static_cast<float>(x[(2 * et) * 64 + j]);
        const float x1 = static_cast<float>(x[(2 * et + 1) * 64 + j]);
        const float p = x0 * x0;
        v[h] = sycl::fma(x1, x1, p);
    }
    red[et * 32 + j0] = v[0] + v[1];  // 64 -> 32
    sycl::group_barrier(it.get_group());
    if (sgi < 32) {  // sub-group sgi reduces emulated thread et = sgi: 32 -> 16 -> ... -> 1
        float a = red[sgi * 32 + lane] + red[sgi * 32 + lane + 16];
        a = a + sycl::shift_group_left(sg, a, 8);
        a = a + sycl::shift_group_left(sg, a, 4);
        a = a + sycl::shift_group_left(sg, a, 2);
        a = a + sycl::shift_group_left(sg, a, 1);
        if (lane == 0) red[1024 + sgi] = a * 0.000244140625f;  // / 4096 (math.inv(4096) = 2^-12)
    }
    sycl::group_barrier(it.get_group());
    if (sgi == 0) {
        float a = red[1024 + lane] + red[1024 + lane + 16];
        a = a + sycl::shift_group_left(sg, a, 8);
        a = a + sycl::shift_group_left(sg, a, 4);
        a = a + sycl::shift_group_left(sg, a, 2);
        a = a + sycl::shift_group_left(sg, a, 1);
        const float scale = hw_rsqrt(sycl::group_broadcast(sg, a, 0) + eps);
        if (lane == 0) red[1056 - 1] = scale;
    }
#endif
    sycl::group_barrier(it.get_group());
    const float scale = red[1056 - 1];
#pragma unroll
    for (int k = 0; k < 4096 / MWG; ++k) {
        const int i = t + k * MWG;
        const float xv = static_cast<float>(x[i]);
        const float s1 = xv * scale;
        out[i] = static_cast<bf16>(s1 * wv[k]);
    }
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::work_group);
    sycl::group_barrier(it.get_group());
}

inline bf16 bf16_add(bf16 a, bf16 b) { return static_cast<bf16>(static_cast<float>(a) + static_cast<float>(b)); }
inline bf16 bf16_mul(bf16 a, bf16 b) { return static_cast<bf16>(static_cast<float>(a) * static_cast<float>(b)); }
// fused_scaleback: float(acc) * x_scale[r] * channel_scale[n], one BF16 cast
inline bf16 scaleback(int32_t acc, float xs, float sc) {
#pragma clang fp contract(off)
    float f = static_cast<float>(acc);
    f = f * xs;
    f = f * sc;
    return static_cast<bf16>(f);
}
}  // namespace mono
}  // namespace mono_decode_xpu
