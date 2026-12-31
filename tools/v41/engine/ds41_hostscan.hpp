// tools/v41/engine/ds41_hostscan.hpp - STRATA_HOST_SIMD=1 (default off): the decode loop's scans over a whole vocabulary
// row (129,280 floats) with AVX2 instead of one entry at a time.  Exact: every function here returns the same bits as the
// plain loop it stands in for (NaN, ties and signed zeros included; test_ds41_hostscan compares them), so no token, draft
// width or random draw changes.  Without the switch, without AVX2 or on another architecture the callers keep their loops.
//
// The engine's sources are built for plain x64 (SSE2).  The AVX2 functions are therefore never inlined, do vector work
// only (sums and logarithms stay in the callers' scalar code, in the old order) and end with vzeroupper.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(_M_X64) || defined(__x86_64__)
#define DS41_HOSTSCAN_X86 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define DS41_HOSTSCAN_AVX2 __declspec(noinline)
#else
#define DS41_HOSTSCAN_AVX2 __attribute__((noinline, target("avx2")))
#endif

namespace ds41_hostscan {

/// This CPU has AVX2 and the OS saves its registers (STRATA_FORCE_ISA=avx / sse / none: as if it had not).
inline bool cpu_ok() {
#if defined(DS41_HOSTSCAN_X86)
    static const bool ok = [] {
        if (const char * f = std::getenv("STRATA_FORCE_ISA"))
            if (!std::strcmp(f, "avx") || !std::strcmp(f, "sse") || !std::strcmp(f, "sse4.2") || !std::strcmp(f, "none")) return false;
        unsigned r[4] = { 0, 0, 0, 0 };
        auto cpuid = [&](unsigned leaf) {
#if defined(_MSC_VER)
            int x[4];
            __cpuidex(x, (int) leaf, 0);
            for (int i = 0; i < 4; ++i) r[i] = (unsigned) x[i];
#else
            __cpuid_count(leaf, 0, r[0], r[1], r[2], r[3]);
#endif
        };
        cpuid(0);
        if (r[0] < 7) return false;
        cpuid(1);
        if (!((r[2] >> 27) & 1u) || !((r[2] >> 28) & 1u)) return false;   // OSXSAVE, AVX
#if defined(_MSC_VER)
        const unsigned long long xcr0 = _xgetbv(0);
#else
        unsigned lo = 0, hi = 0;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        const unsigned long long xcr0 = ((unsigned long long) hi << 32) | lo;
#endif
        if ((xcr0 & 6) != 6) return false;
        cpuid(7);
        return ((r[1] >> 5) & 1u) != 0;
    }();
    return ok;
#else
    return false;
#endif
}

/// STRATA_HOST_SIMD=1 on a CPU that can.  Says once which way it went when the switch is set.
inline bool on() {
    static const bool v = [] {
        const char * e = std::getenv("STRATA_HOST_SIMD");
        if (!e || !e[0] || e[0] == '0') return false;
        const bool ok = cpu_ok();
        std::fprintf(stderr, "host scans: %s\n", ok ? "AVX2 (STRATA_HOST_SIMD, same results)"
                                                    : "STRATA_HOST_SIMD is set, but this CPU has no AVX2 - the plain loops stay");
        return ok;
    }();
    return v;
}

/// One layer's route bias from its residency rows (Ds41MoeTier::residency_rows; null = no expert there): `in_vram` for an
/// expert in a VRAM slot, `on_file` for one neither there nor in the arena, 0 for the rest.
inline void bias_row(const int32_t * vram, const int32_t * arena, int64_t n, float in_vram, float on_file, float * out) {
    for (int64_t e = 0; e < n; ++e)
        out[e] = vram && vram[e] >= 0 ? in_vram : arena && arena[e] >= 0 ? 0.0f : on_file;
}

#if defined(DS41_HOSTSCAN_X86)

/// The set bits of an 8-lane compare mask as indices base + lane, ascending.
inline int put_bits(unsigned m, int32_t base, int32_t * out, int n) {
    while (m) {
#if defined(_MSC_VER) && !defined(__clang__)
        unsigned long b;
        _BitScanForward(&b, m);
#else
        const int b = __builtin_ctz(m);
#endif
        out[n++] = base + (int32_t) b;
        m &= m - 1;
    }
    return n;
}

/// Draft rows (a cumulative distribution): the x in [lo, lo + n8) (lo >= 1, n8 a multiple of 8) whose step
/// min(1, cdf[x]) - min(1, cdf[x - 1]) may exceed 1e-6.  A superset: a difference of two floats rounded to float is
/// monotone in the exact difference, so none above 1e-6 falls below 0.999e-6; the caller tests each hit in double.
DS41_HOSTSCAN_AVX2 inline int cdf_steps_avx2(const float * cdf, int64_t lo, int64_t n8, int32_t * out) {
    const __m256 one = _mm256_set1_ps(1.0f), thr = _mm256_set1_ps(0.999e-6f);
    int n = 0;
    for (int64_t x = lo; x < lo + n8; x += 8) {
        const __m256 c = _mm256_min_ps(_mm256_loadu_ps(cdf + x), one);       // (NaN -> 1, as std::min(1.0, c))
        const __m256 p = _mm256_min_ps(_mm256_loadu_ps(cdf + x - 1), one);
        const unsigned m = (unsigned) _mm256_movemask_ps(_mm256_cmp_ps(_mm256_sub_ps(c, p), thr, _CMP_GE_OQ));
        if (m) n = put_bits(m, (int32_t) x, out, n);
    }
    _mm256_zeroupper();
    return n;
}

/// The largest step max(0, min(1, cdf[x]) - min(1, cdf[x - 1])) over [lo, lo + n8), in double as the plain loop.
DS41_HOSTSCAN_AVX2 inline double cdf_max_step_avx2(const float * cdf, int64_t lo, int64_t n8) {
    const __m256d one = _mm256_set1_pd(1.0);
    __m256d a = _mm256_setzero_pd(), b = _mm256_setzero_pd();
    for (int64_t x = lo; x < lo + n8; x += 8) {
        const __m256d c0 = _mm256_min_pd(_mm256_cvtps_pd(_mm_loadu_ps(cdf + x)), one);
        const __m256d p0 = _mm256_min_pd(_mm256_cvtps_pd(_mm_loadu_ps(cdf + x - 1)), one);
        const __m256d c1 = _mm256_min_pd(_mm256_cvtps_pd(_mm_loadu_ps(cdf + x + 4)), one);
        const __m256d p1 = _mm256_min_pd(_mm256_cvtps_pd(_mm_loadu_ps(cdf + x + 3)), one);
        a = _mm256_max_pd(_mm256_sub_pd(c0, p0), a);   // (a NaN difference keeps the accumulator)
        b = _mm256_max_pd(_mm256_sub_pd(c1, p1), b);
    }
    double v[4];
    _mm256_storeu_pd(v, _mm256_max_pd(a, b));
    _mm256_zeroupper();
    double m = 0.0;
    for (int i = 0; i < 4; ++i) m = v[i] > m ? v[i] : m;
    return m;
}

/// Logits: out[b] = the largest of row[b * bs .. b * bs + bs), b < nb, NaN skipped (-inf when nothing else); bs >= 8.
DS41_HOSTSCAN_AVX2 inline void block_max_avx2(const float * row, int nb, int bs, float * out) {
    const __m256i lane0 = _mm256_setr_epi32(-1, 0, 0, 0, 0, 0, 0, 0);
    for (int b = 0; b < nb; ++b) {
        const float * r = row + (size_t) b * (size_t) bs;
        __m256 m = _mm256_set1_ps(-HUGE_VALF);
        for (int j = 0; j + 8 <= bs; j += 8) m = _mm256_max_ps(_mm256_loadu_ps(r + j), m);   // (a NaN keeps m)
        m = _mm256_max_ps(_mm256_loadu_ps(r + bs - 8), m);                                   // the tail, overlapping
        // 256-bit instructions to the end: an SSE-encoded one here would stall older CPUs once per block
        m = _mm256_max_ps(m, _mm256_permute2f128_ps(m, m, 1));
        m = _mm256_max_ps(m, _mm256_permute_ps(m, 0x4e));
        m = _mm256_max_ps(m, _mm256_permute_ps(m, 0xb1));
        _mm256_maskstore_ps(out + b, lane0, m);
    }
    _mm256_zeroupper();
}

/// The i in [lo, lo + n8) (n8 a multiple of 8) with row[i] >= t, ascending; -1 when one of the entries is NaN.
DS41_HOSTSCAN_AVX2 inline int at_least_avx2(const float * row, int lo, int n8, float t, int32_t * out) {
    const __m256 vt = _mm256_set1_ps(t);
    __m256 nan = _mm256_setzero_ps();
    int n = 0;
    for (int i = lo; i < lo + n8; i += 8) {
        const __m256 v = _mm256_loadu_ps(row + i);
        nan = _mm256_or_ps(nan, _mm256_cmp_ps(v, v, _CMP_UNORD_Q));
        const unsigned m = (unsigned) _mm256_movemask_ps(_mm256_cmp_ps(v, vt, _CMP_GE_OQ));
        if (m) n = put_bits(m, i, out, n);
    }
    const bool bad = _mm256_movemask_ps(nan) != 0;
    _mm256_zeroupper();
    return bad ? -1 : n;
}

/// std::max_element's index (the first of equal maxima) over row[0 .. n), n >= 32; -1 when an entry is NaN (the answer
/// then depends on where the NaN sits: the caller runs the plain search).
DS41_HOSTSCAN_AVX2 inline int argmax_avx2(const float * row, int n) {
    __m256 a = _mm256_set1_ps(-HUGE_VALF), b = a, c = a, d = a, nan = _mm256_setzero_ps();
    int i = 0;
    for (;; i += 32) {
        if (i + 32 > n) {
            if (i == n) break;
            i = n - 32;   // the tail, overlapping
        }
        const __m256 v0 = _mm256_loadu_ps(row + i), v1 = _mm256_loadu_ps(row + i + 8);
        const __m256 v2 = _mm256_loadu_ps(row + i + 16), v3 = _mm256_loadu_ps(row + i + 24);
        nan = _mm256_or_ps(nan, _mm256_or_ps(_mm256_cmp_ps(v0, v1, _CMP_UNORD_Q), _mm256_cmp_ps(v2, v3, _CMP_UNORD_Q)));
        a = _mm256_max_ps(v0, a);
        b = _mm256_max_ps(v1, b);
        c = _mm256_max_ps(v2, c);
        d = _mm256_max_ps(v3, d);
    }
    a = _mm256_max_ps(_mm256_max_ps(a, b), _mm256_max_ps(c, d));
    a = _mm256_max_ps(a, _mm256_permute2f128_ps(a, a, 1));
    a = _mm256_max_ps(a, _mm256_permute_ps(a, 0x4e));
    a = _mm256_max_ps(a, _mm256_permute_ps(a, 0xb1));   // the maximum in every lane
    int at = -1;
    if (_mm256_movemask_ps(nan) == 0) {
        for (int j = 0; at < 0; j = j + 16 <= n ? j + 8 : n - 8) {   // its first place (+0 equals -0, as for max_element)
            const unsigned e = (unsigned) _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(row + j), a, _CMP_EQ_OQ));
            int32_t hit[8];
            if (e) { put_bits(e, j, hit, 0); at = hit[0]; }
        }
    }
    _mm256_zeroupper();
    return at;
}

/// dst[i] += src[i] * f for i < n8 (a multiple of 8).  With f = 1 / 2^k that is dst[i] += src[i] / 2^k, bit for bit.
DS41_HOSTSCAN_AVX2 inline void add_scaled_avx2(float * dst, const float * src, int64_t n8, float f) {
    const __m256 vf = _mm256_set1_ps(f);
    for (int64_t i = 0; i < n8; i += 8)
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_mul_ps(_mm256_loadu_ps(src + i), vf)));
    _mm256_zeroupper();
}

#endif   // DS41_HOSTSCAN_X86

}  // namespace ds41_hostscan
