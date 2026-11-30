#pragma once

// Four-lane double abstraction. The RPC evaluation packs the four polynomials
// (line_num, line_den, samp_num, samp_den) into the four lanes, so one vector
// operation advances all four at once. Only AVX1 instructions are used; the
// baseline fallback is a plain struct that any compiler handles.
//
// No FMA is used on purpose: keeping separate multiply and add reproduces the
// scalar accumulation rounding bit for bit, and on modern cores the 2-cycle
// vector-add latency makes the sequential accumulation chain no slower than an
// FMA chain would be.

#include <cmath>

#if defined(__AVX__) || defined(__AVX2__)
#define RPCTRI_TURBO_AVX 1
#include <immintrin.h>
#else
#define RPCTRI_TURBO_AVX 0
#endif

namespace rpctri_turbo {
namespace simd {

#if RPCTRI_TURBO_AVX

using V4 = __m256d;

inline V4 zero() { return _mm256_setzero_pd(); }
inline V4 load(const double* aligned) { return _mm256_load_pd(aligned); }
inline void store(double* aligned, V4 value) { _mm256_store_pd(aligned, value); }
inline V4 broadcast(const double* scalar) { return _mm256_broadcast_sd(scalar); }
inline V4 broadcast(double scalar) { return _mm256_set1_pd(scalar); }
inline V4 mul(V4 a, V4 b) { return _mm256_mul_pd(a, b); }
inline V4 add(V4 a, V4 b) { return _mm256_add_pd(a, b); }
inline V4 div4(V4 a, V4 b) { return _mm256_div_pd(a, b); }
inline V4 sqrt4(V4 a) { return _mm256_sqrt_pd(a); }
// (a1, a0, a3, a2)
inline V4 swap_pairs(V4 a) { return _mm256_permute_pd(a, 0x5); }
// (a0 - a1, b0 - b1, a2 - a3, b2 - b3)
inline V4 sub_pairs2(V4 a, V4 b) { return _mm256_hsub_pd(a, b); }
// (a0, a1, b0, b1)
inline V4 low_high(V4 a, V4 b) { return _mm256_permute2f128_pd(a, b, 0x20); }
// (a2, a3, b2, b3)
inline V4 high_high(V4 a, V4 b) { return _mm256_permute2f128_pd(a, b, 0x31); }

#else

struct alignas(32) V4 {
    double lane[4];
};

inline V4 zero() { return V4{{0.0, 0.0, 0.0, 0.0}}; }
inline V4 load(const double* aligned) {
    return V4{{aligned[0], aligned[1], aligned[2], aligned[3]}};
}
inline void store(double* aligned, V4 value) {
    aligned[0] = value.lane[0];
    aligned[1] = value.lane[1];
    aligned[2] = value.lane[2];
    aligned[3] = value.lane[3];
}
inline V4 broadcast(const double* scalar) {
    return V4{{*scalar, *scalar, *scalar, *scalar}};
}
inline V4 broadcast(double scalar) { return V4{{scalar, scalar, scalar, scalar}}; }
inline V4 mul(V4 a, V4 b) {
    return V4{{a.lane[0] * b.lane[0], a.lane[1] * b.lane[1],
               a.lane[2] * b.lane[2], a.lane[3] * b.lane[3]}};
}
inline V4 add(V4 a, V4 b) {
    return V4{{a.lane[0] + b.lane[0], a.lane[1] + b.lane[1],
               a.lane[2] + b.lane[2], a.lane[3] + b.lane[3]}};
}
inline V4 div4(V4 a, V4 b) {
    return V4{{a.lane[0] / b.lane[0], a.lane[1] / b.lane[1],
               a.lane[2] / b.lane[2], a.lane[3] / b.lane[3]}};
}
inline V4 sqrt4(V4 a) {
    return V4{{std::sqrt(a.lane[0]), std::sqrt(a.lane[1]),
               std::sqrt(a.lane[2]), std::sqrt(a.lane[3])}};
}
inline V4 swap_pairs(V4 a) {
    return V4{{a.lane[1], a.lane[0], a.lane[3], a.lane[2]}};
}
inline V4 sub_pairs2(V4 a, V4 b) {
    return V4{{a.lane[0] - a.lane[1], b.lane[0] - b.lane[1],
               a.lane[2] - a.lane[3], b.lane[2] - b.lane[3]}};
}
inline V4 low_high(V4 a, V4 b) {
    return V4{{a.lane[0], a.lane[1], b.lane[0], b.lane[1]}};
}
inline V4 high_high(V4 a, V4 b) {
    return V4{{a.lane[2], a.lane[3], b.lane[2], b.lane[3]}};
}

#endif

}  // namespace simd
}  // namespace rpctri_turbo
