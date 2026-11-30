/* SIMD / fixed-point accelerated MGM path aggregation.
 *
 * This is an accelerated re-implementation of the wavefront in mgm() that
 * follows the classic OpenCV StereoSGBM recipe:
 *
 *   1. fixed point:  the float cost volume is quantized once to uint16 with a
 *      power-of-two scale, so every cost/penalty comparison becomes integer
 *      work and the whole volume takes half the memory traffic;
 *   2. saturating integer arithmetic:  adds/subs saturate instead of branching,
 *      which also gives a natural, propagating representation of INFINITY;
 *   3. shifts instead of divisions:  the "/ howmany" of the MGM edge potential
 *      is a >> 1 / >> 2 with round-to-nearest;
 *   4. sentinel padding:  disparity index -1 and ndisp are materialized as
 *      0xFFFF, so the o-1 / o+1 look-ups become plain unaligned loads and the
 *      per-label boundary branches disappear;
 *   5. AVX2:  16 disparity labels per instruction (_mm256_*_epu16), with an
 *      SSE4.1 8-wide path and a portable scalar path;
 *   6. restructured memory:  Lr is no longer a full second cost volume.  The
 *      diagonal wavefront only ever needs 4 consecutive positions of each scan
 *      line, so Lr becomes a small ring buffer that stays in cache.  This
 *      removes the per-direction Lr allocation, the per-direction "Lr = CC"
 *      reset and the separate "S += Lr" pass (it is fused into the update).
 *
 * The aggregation identity is preserved exactly; only the cost values are
 * quantized.  See docs/ACCELERATION_REPORT.md for the measured error.
 *
 * Supported configuration (otherwise the caller falls back to the reference
 * float implementation, bit for bit):
 *   - one disparity range shared by every pixel;
 *   - SGM potentials (not USE_TRUNCATED_LINEAR_POTENTIALS, not TSGM_2LMIN);
 *   - MGM regularity level 1, 2 or 4;
 *   - no image dependent edge weights (aP2 == 1);
 *   - non-negative costs whose dynamic range allows a scale >= 4.
 */
#ifndef MGM_SIMD_AGGREGATE_H_
#define MGM_SIMD_AGGREGATE_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "smartparameter.h"
#include "mgm_hugepage.h"
#include "img.h"
#include "img_tools.h"
#include "point.h"
#include "mgm_profile.h"

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386) || defined(_M_IX86)
#  define MGM_SIMD_X86 1
#  include <immintrin.h>
#else
#  define MGM_SIMD_X86 0
#endif

#if MGM_SIMD_X86 && (defined(__GNUC__) || defined(__clang__))
   // Function level dispatch: the AVX2 kernels are compiled for AVX2 even when
   // the translation unit targets the base ISA, and are only ever *called*
   // after __builtin_cpu_supports() says the host has them.
#  define MGM_SIMD_TARGET_AVX2 __attribute__((target("avx2")))
#  define MGM_SIMD_TARGET_SSE41 __attribute__((target("sse4.1")))
#  define MGM_SIMD_RUNTIME_DISPATCH 1
#else
#  define MGM_SIMD_TARGET_AVX2
#  define MGM_SIMD_TARGET_SSE41
#  define MGM_SIMD_RUNTIME_DISPATCH 0
#endif

namespace mgm_simd {

// 1: use the accelerated path when the configuration allows it.
SMART_PARAMETER_INT(MGM_SIMD_AGG, 1)
// 1: ignore AVX2/SSE4.1 and run the portable integer kernel (for A/B checks).
SMART_PARAMETER_INT(MGM_SIMD_SCALAR, 0)
// Override the automatically selected fixed point shift (0: automatic).
SMART_PARAMETER_INT(MGM_SIMD_SHIFT, 0)
// Label count granularity of one cost volume row, in uint16 units.  Measured:
// padding rows out to a full cache line costs more in extra labels than it
// saves in split lines, so the default is just the SIMD width.
SMART_PARAMETER_INT(MGM_SIMD_ROWALIGN, 16)
// Distance, in scan positions, of the software prefetch inside a scan line.
SMART_PARAMETER_INT(MGM_SIMD_PREFETCH, 4)

typedef uint16_t cost16;

static const int kInf = 0xFFFF;      // saturating "+infinity" marker
static const int kSafeMax = 64000;   // every finite quantity stays below this
static const int kHeadPad = 16;      // sentinel labels before label 0
static const int kTailPad = 16;      // sentinel labels after the last label
static const int kRing = 4;          // ring buffer positions per scan line

/*----------------------------------------------------------------- memory --*/

// Aligned uint16 storage.  Alignment matters three times here: the aligned
// AVX2 loads/stores, keeping one scan line of the ring buffer off the cache
// lines of its neighbours, and letting the kernel back the big volumes with
// 2 MB pages.  The column-major passes stride a full image row per step, so
// without huge pages they miss the TLB on nearly every pixel.
struct Buffer16 {
   void *raw;
   cost16 *ptr;
   size_t count;
   size_t capacity;

   Buffer16() : raw(NULL), ptr(NULL), count(0), capacity(0) {}
   ~Buffer16() { release(); }

   void release()
   {
      if (raw) std::free(raw);
      raw = NULL; ptr = NULL; count = 0; capacity = 0;
   }

   // Grow-only: mgm() is called once per MI/TSGM iteration on the same
   // geometry, and re-faulting 50+ MB of fresh pages every time is pure loss.
   bool allocate(size_t n)
   {
      if (raw && capacity >= n) { count = n; return true; }
      release();
      const size_t bytes = n*sizeof(cost16);
      const size_t huge = mgm_hugepage::kHugeSize;
      const size_t align = bytes >= huge ? huge : size_t(64);
      const size_t padded = ((bytes + align - 1)/align)*align;
#if defined(__GNUC__) && !defined(_WIN32)
      if (posix_memalign(&raw, align, padded) != 0) raw = NULL;
#else
      raw = std::malloc(padded + align);
#endif
      if (!raw) { ptr = NULL; count = 0; capacity = 0; return false; }
      uintptr_t base = reinterpret_cast<uintptr_t>(raw);
      ptr = reinterpret_cast<cost16*>((base + align - 1) & ~static_cast<uintptr_t>(align - 1));
      mgm_hugepage::advise(ptr, padded);
      count = n;
      capacity = n;
      return true;
   }

 private:
   Buffer16(const Buffer16 &);
   Buffer16 &operator=(const Buffer16 &);
};

inline int round_up(int value, int multiple)
{
   return ((value + multiple - 1) / multiple) * multiple;
}

// Touch the cache lines of one interleaved pixel record.
inline void prefetch(const cost16 *address, int elements)
{
#if defined(__GNUC__) || defined(__clang__)
   for (int i = 0; i < elements; i += 32) __builtin_prefetch(address + i, 0, 1);
#elif MGM_SIMD_X86 && defined(_MSC_VER)
   for (int i = 0; i < elements; i += 32)
      _mm_prefetch(reinterpret_cast<const char*>(address + i), _MM_HINT_T1);
#else
   (void)address; (void)elements;
#endif
}

/*------------------------------------------------------- portable kernels --*/

static inline int sat_add(int a, int b)
{
   const int s = a + b;
   return s > kInf ? kInf : s;
}

static inline int sat_sub(int a, int b)
{
   const int s = a - b;
   return s < 0 ? 0 : s;
}

// One MGM update for a single pixel.
//   Lk / mk : neighbour k message and its minimum over all labels
//   C       : matching costs of this pixel
//   Lp      : output message
//   Sacc    : running sum of (Lp - C) over the directions processed so far
// HOW is the MGM regularity level (number of neighbours actually used).
// FIRST selects the variant used by the first pass, which stores into the
// accumulator instead of adding to it -- that removes both the clearing sweep
// and one full read of the accumulator.
template<int HOW, int FIRST>
static void kernel_generic(const cost16 *C,
                           const cost16 *L1, int m1, const cost16 *L2, int m2,
                           const cost16 *L3, int m3, const cost16 *L4, int m4,
                           cost16 *Lp, cost16 *Sacc,
                           int ndp, int P1q, int P2q, int *out_min)
{
   const int cap1 = sat_add(m1, P2q);
   const int cap2 = HOW >= 2 ? sat_add(m2, P2q) : 0;
   const int cap3 = HOW >= 3 ? sat_add(m3, P2q) : 0;
   const int cap4 = HOW >= 4 ? sat_add(m4, P2q) : 0;
   const int bias = HOW == 4 ? 2 : (HOW == 2 ? 1 : 0);
   const int shift = HOW == 4 ? 2 : (HOW == 2 ? 1 : 0);
   int running = kInf;

   for (int i = 0; i < ndp; ++i) {
      int acc;
      {
         const int side = L1[i-1] < L1[i+1] ? L1[i-1] : L1[i+1];
         int t = sat_add(side, P1q);
         if (L1[i] < t) t = L1[i];
         if (cap1 < t) t = cap1;
         acc = t - m1;
      }
      if (HOW >= 2) {
         const int side = L2[i-1] < L2[i+1] ? L2[i-1] : L2[i+1];
         int t = sat_add(side, P1q);
         if (L2[i] < t) t = L2[i];
         if (cap2 < t) t = cap2;
         acc += t - m2;
      }
      if (HOW >= 3) {
         const int side = L3[i-1] < L3[i+1] ? L3[i-1] : L3[i+1];
         int t = sat_add(side, P1q);
         if (L3[i] < t) t = L3[i];
         if (cap3 < t) t = cap3;
         acc += t - m3;
      }
      if (HOW >= 4) {
         const int side = L4[i-1] < L4[i+1] ? L4[i-1] : L4[i+1];
         int t = sat_add(side, P1q);
         if (L4[i] < t) t = L4[i];
         if (cap4 < t) t = cap4;
         acc += t - m4;
      }
      const int c = C[i];
      const int value = sat_add(c, (acc + bias) >> shift);
      Lp[i] = static_cast<cost16>(value);
      Sacc[i] = static_cast<cost16>(FIRST ? (value - c)
                                          : sat_add(Sacc[i], value - c));
      if (value < running) running = value;
   }
   *out_min = running;
}

/*------------------------------------------------------------ AVX2 kernel --*/

#if MGM_SIMD_X86

#define MGM_SIMD_STEP(LN, MV, CAP)                                           \
   {                                                                         \
      const __m256i a = _mm256_loadu_si256((const __m256i*)(LN + i - 1));    \
      const __m256i b = _mm256_loadu_si256((const __m256i*)(LN + i + 1));    \
      const __m256i m = _mm256_load_si256 ((const __m256i*)(LN + i));        \
      __m256i t = _mm256_adds_epu16(_mm256_min_epu16(a, b), vP1);            \
      t = _mm256_min_epu16(t, m);                                            \
      t = _mm256_min_epu16(t, CAP);                                          \
      acc = _mm256_adds_epu16(acc, _mm256_subs_epu16(t, MV));                \
   }

template<int HOW, int FIRST>
MGM_SIMD_TARGET_AVX2
static void kernel_avx2(const cost16 *C,
                        const cost16 *L1, int m1, const cost16 *L2, int m2,
                        const cost16 *L3, int m3, const cost16 *L4, int m4,
                        cost16 *Lp, cost16 *Sacc,
                        int ndp, int P1q, int P2q, int *out_min)
{
   const __m256i vP1 = _mm256_set1_epi16(static_cast<short>(P1q));
   const __m256i vm1 = _mm256_set1_epi16(static_cast<short>(m1));
   const __m256i vm2 = _mm256_set1_epi16(static_cast<short>(m2));
   const __m256i vm3 = _mm256_set1_epi16(static_cast<short>(m3));
   const __m256i vm4 = _mm256_set1_epi16(static_cast<short>(m4));
   const __m256i cap1 = _mm256_set1_epi16(static_cast<short>(sat_add(m1, P2q)));
   const __m256i cap2 = _mm256_set1_epi16(static_cast<short>(sat_add(m2, P2q)));
   const __m256i cap3 = _mm256_set1_epi16(static_cast<short>(sat_add(m3, P2q)));
   const __m256i cap4 = _mm256_set1_epi16(static_cast<short>(sat_add(m4, P2q)));
   const int bias = HOW == 4 ? 2 : (HOW == 2 ? 1 : 0);
   const __m256i vbias = _mm256_set1_epi16(static_cast<short>(bias));
   __m256i vmin = _mm256_set1_epi16(static_cast<short>(0xFFFF));

   for (int i = 0; i < ndp; i += 16) {
      __m256i acc = _mm256_setzero_si256();
      MGM_SIMD_STEP(L1, vm1, cap1)
      if (HOW >= 2) MGM_SIMD_STEP(L2, vm2, cap2)
      if (HOW >= 3) MGM_SIMD_STEP(L3, vm3, cap3)
      if (HOW >= 4) MGM_SIMD_STEP(L4, vm4, cap4)

      const __m256i c = _mm256_load_si256((const __m256i*)(C + i));
      __m256i edge = _mm256_adds_epu16(acc, vbias);
      if (HOW == 4)      edge = _mm256_srli_epi16(edge, 2);
      else if (HOW == 2) edge = _mm256_srli_epi16(edge, 1);
      const __m256i value = _mm256_adds_epu16(c, edge);
      _mm256_store_si256((__m256i*)(Lp + i), value);

      const __m256i edge_only = _mm256_subs_epu16(value, c);
      if (FIRST) {
         _mm256_store_si256((__m256i*)(Sacc + i), edge_only);
      } else {
         const __m256i s = _mm256_load_si256((const __m256i*)(Sacc + i));
         _mm256_store_si256((__m256i*)(Sacc + i), _mm256_adds_epu16(s, edge_only));
      }
      vmin = _mm256_min_epu16(vmin, value);
   }

   __m128i half = _mm_min_epu16(_mm256_castsi256_si128(vmin),
                                _mm256_extracti128_si256(vmin, 1));
   *out_min = _mm_extract_epi16(_mm_minpos_epu16(half), 0);
}

#undef MGM_SIMD_STEP

/*---------------------------------------------------------- SSE4.1 kernel --*/

#define MGM_SIMD_STEP(LN, MV, CAP)                                           \
   {                                                                         \
      const __m128i a = _mm_loadu_si128((const __m128i*)(LN + i - 1));       \
      const __m128i b = _mm_loadu_si128((const __m128i*)(LN + i + 1));       \
      const __m128i m = _mm_load_si128 ((const __m128i*)(LN + i));           \
      __m128i t = _mm_adds_epu16(_mm_min_epu16(a, b), vP1);                  \
      t = _mm_min_epu16(t, m);                                               \
      t = _mm_min_epu16(t, CAP);                                             \
      acc = _mm_adds_epu16(acc, _mm_subs_epu16(t, MV));                      \
   }

template<int HOW, int FIRST>
MGM_SIMD_TARGET_SSE41
static void kernel_sse41(const cost16 *C,
                         const cost16 *L1, int m1, const cost16 *L2, int m2,
                         const cost16 *L3, int m3, const cost16 *L4, int m4,
                         cost16 *Lp, cost16 *Sacc,
                         int ndp, int P1q, int P2q, int *out_min)
{
   const __m128i vP1 = _mm_set1_epi16(static_cast<short>(P1q));
   const __m128i vm1 = _mm_set1_epi16(static_cast<short>(m1));
   const __m128i vm2 = _mm_set1_epi16(static_cast<short>(m2));
   const __m128i vm3 = _mm_set1_epi16(static_cast<short>(m3));
   const __m128i vm4 = _mm_set1_epi16(static_cast<short>(m4));
   const __m128i cap1 = _mm_set1_epi16(static_cast<short>(sat_add(m1, P2q)));
   const __m128i cap2 = _mm_set1_epi16(static_cast<short>(sat_add(m2, P2q)));
   const __m128i cap3 = _mm_set1_epi16(static_cast<short>(sat_add(m3, P2q)));
   const __m128i cap4 = _mm_set1_epi16(static_cast<short>(sat_add(m4, P2q)));
   const int bias = HOW == 4 ? 2 : (HOW == 2 ? 1 : 0);
   const __m128i vbias = _mm_set1_epi16(static_cast<short>(bias));
   __m128i vmin = _mm_set1_epi16(static_cast<short>(0xFFFF));

   for (int i = 0; i < ndp; i += 8) {
      __m128i acc = _mm_setzero_si128();
      MGM_SIMD_STEP(L1, vm1, cap1)
      if (HOW >= 2) MGM_SIMD_STEP(L2, vm2, cap2)
      if (HOW >= 3) MGM_SIMD_STEP(L3, vm3, cap3)
      if (HOW >= 4) MGM_SIMD_STEP(L4, vm4, cap4)

      const __m128i c = _mm_load_si128((const __m128i*)(C + i));
      __m128i edge = _mm_adds_epu16(acc, vbias);
      if (HOW == 4)      edge = _mm_srli_epi16(edge, 2);
      else if (HOW == 2) edge = _mm_srli_epi16(edge, 1);
      const __m128i value = _mm_adds_epu16(c, edge);
      _mm_store_si128((__m128i*)(Lp + i), value);

      const __m128i edge_only = _mm_subs_epu16(value, c);
      if (FIRST) {
         _mm_store_si128((__m128i*)(Sacc + i), edge_only);
      } else {
         const __m128i s = _mm_load_si128((const __m128i*)(Sacc + i));
         _mm_store_si128((__m128i*)(Sacc + i), _mm_adds_epu16(s, edge_only));
      }
      vmin = _mm_min_epu16(vmin, value);
   }

   *out_min = _mm_extract_epi16(_mm_minpos_epu16(vmin), 0);
}

#undef MGM_SIMD_STEP

#endif // MGM_SIMD_X86

/*---------------------------------------------------------------- runtime --*/

enum KernelKind { KERNEL_SCALAR = 0, KERNEL_SSE41 = 1, KERNEL_AVX2 = 2 };

inline KernelKind pick_kernel()
{
   if (MGM_SIMD_SCALAR()) return KERNEL_SCALAR;
#if MGM_SIMD_X86 && MGM_SIMD_RUNTIME_DISPATCH
   if (__builtin_cpu_supports("avx2")) return KERNEL_AVX2;
   if (__builtin_cpu_supports("sse4.1")) return KERNEL_SSE41;
#elif MGM_SIMD_X86 && defined(__AVX2__)
   return KERNEL_AVX2;
#elif MGM_SIMD_X86 && defined(__SSE4_1__)
   return KERNEL_SSE41;
#endif
   return KERNEL_SCALAR;
}

inline const char *kernel_name(KernelKind kind)
{
   switch (kind) {
      case KERNEL_AVX2:  return "avx2";
      case KERNEL_SSE41: return "sse4.1";
      default:           return "scalar";
   }
}

// The kernel is selected once per run, not once per pixel.
typedef void (*kernel_fn)(const cost16*, const cost16*, int, const cost16*, int,
                          const cost16*, int, const cost16*, int,
                          cost16*, cost16*, int, int, int, int*);

template<int FIRST>
inline kernel_fn select_kernel_variant(KernelKind kind, int howmany)
{
#if MGM_SIMD_X86
   if (kind == KERNEL_AVX2) {
      if (howmany == 4) return &kernel_avx2<4, FIRST>;
      if (howmany == 2) return &kernel_avx2<2, FIRST>;
      if (howmany == 1) return &kernel_avx2<1, FIRST>;
   }
   if (kind == KERNEL_SSE41) {
      if (howmany == 4) return &kernel_sse41<4, FIRST>;
      if (howmany == 2) return &kernel_sse41<2, FIRST>;
      if (howmany == 1) return &kernel_sse41<1, FIRST>;
   }
#else
   (void)kind;
#endif
   if (howmany == 4) return &kernel_generic<4, FIRST>;
   if (howmany == 2) return &kernel_generic<2, FIRST>;
   if (howmany == 1) return &kernel_generic<1, FIRST>;
   return NULL;
}

inline kernel_fn select_kernel(KernelKind kind, int howmany, bool first_pass)
{
   return first_pass ? select_kernel_variant<1>(kind, howmany)
                     : select_kernel_variant<0>(kind, howmany);
}

/*------------------------------------------------------------------- plan --*/

struct Plan {
   bool usable;
   int nd;          // number of disparity labels
   int ndp;         // labels padded to the SIMD width
   int dmin;
   int shift;       // fixed point scale is 1 << shift
   float scale;
   float inv_scale;
   int P1q;
   int P2q;
   int lane;        // 8 or 16 depending on the kernel
   KernelKind kind;
   const char *reason;

   Plan() : usable(false), nd(0), ndp(0), dmin(0), shift(0), scale(1.f),
            inv_scale(1.f), P1q(0), P2q(0), lane(16), kind(KERNEL_SCALAR),
            reason("") {}
};

// Choose the largest power-of-two fixed point scale that keeps every quantity
// produced by the aggregation inside uint16.
inline Plan make_plan(const costvolume_t &CC, int npix, float P1, float P2,
                      int NDIR, int howmany, int fix_overcount)
{
   Plan plan;
   plan.kind = pick_kernel();
   plan.lane = (plan.kind == KERNEL_AVX2) ? 16 : ((plan.kind == KERNEL_SSE41) ? 8 : 16);

   if (howmany != 1 && howmany != 2 && howmany != 4) {
      plan.reason = "MGM regularity level is not 1, 2 or 4";
      return plan;
   }

   const int dmin = CC[0].min;
   const int dmax = CC[0].max;
   int uniform = 1;
   #pragma omp parallel for reduction(min:uniform)
   for (int p = 0; p < npix; ++p)
      if (CC[p].min != dmin || CC[p].max != dmax) uniform = 0;
   if (!uniform) {
      plan.reason = "per pixel disparity ranges are not uniform";
      return plan;
   }

   plan.nd = dmax - dmin + 1;
   plan.dmin = dmin;
   {
      int align = MGM_SIMD_ROWALIGN();
      if (align < plan.lane) align = plan.lane;
      align = round_up(align, plan.lane);
      plan.ndp = round_up(plan.nd, align);
   }

   // Dynamic range of the data term.  The comparisons are written so that the
   // non-finite entries fall out on their own (every comparison against a NaN
   // or an infinity is false), which keeps this scan branch free and lets the
   // compiler turn it into plain vmaxps/vminps.
   const float kBig = 1e30f;
   float cmax = 0.0f;
   float cneg = 0.0f;
   int finite_count = 0;
   #pragma omp parallel for schedule(static) reduction(max:cmax) \
                            reduction(min:cneg) reduction(+:finite_count)
   for (int p = 0; p < npix; ++p) {
      const float *row = CC[p].data;
      for (int k = 0; k < plan.nd; ++k) {
         const float v = row[k];
         const int ok = (v <= kBig) & (v >= -kBig);
         const float t = ok ? v : 0.0f;
         finite_count += ok;
         if (t > cmax) cmax = t;
         if (t < cneg) cneg = t;
      }
   }
   if (!finite_count) {
      plan.reason = "cost volume has no finite entry";
      return plan;
   }
   if (cneg < 0.0f) {
      plan.reason = "cost volume contains negative costs";
      return plan;
   }

   // Bounds, in cost units, of everything that has to fit in uint16:
   //   Lp          <= cmax + P2
   //   minL + P2   <= cmax + 2*P2      (the truncation cap)
   //   Sacc        <= NDIR * P2        (sum of the per direction edge terms)
   //   S           <= cmax + NDIR*P2   (with the overcounting fix)
   //                  NDIR*(cmax+P2)   (without it)
   const double bound_cap = cmax + 2.0*P2;
   const double bound_acc = static_cast<double>(NDIR) * P2;
   const double bound_s = fix_overcount == 1
      ? cmax + static_cast<double>(NDIR)*P2
      : static_cast<double>(NDIR) * (cmax + P2);
   double need = bound_cap;
   if (bound_acc > need) need = bound_acc;
   if (bound_s > need) need = bound_s;
   if (!(need > 0.0)) need = 1.0;

   int shift = 0;
   while (shift < 14 && (need * (1 << (shift + 1))) <= kSafeMax) ++shift;
   if (MGM_SIMD_SHIFT() > 0) shift = MGM_SIMD_SHIFT();
   if (shift < 2 || (need * (1 << shift)) > kSafeMax) {
      plan.reason = "cost dynamic range too large for a >= 1/4 quantization step";
      return plan;
   }

   plan.shift = shift;
   plan.scale = static_cast<float>(1 << shift);
   plan.inv_scale = 1.0f / plan.scale;
   plan.P1q = static_cast<int>(P1 * plan.scale + 0.5f);
   plan.P2q = static_cast<int>(P2 * plan.scale + 0.5f);
   if (plan.P1q > kSafeMax) plan.P1q = kSafeMax;
   if (plan.P2q > kSafeMax) plan.P2q = kSafeMax;
   plan.usable = true;
   plan.reason = "ok";
   return plan;
}

/*--------------------------------------------------------------- quantize --*/

// Quantize the float cost volume and clear the accumulator in the same sweep.
// The two are interleaved per pixel (costs first, accumulator right after), so
// a pass touches one contiguous record per pixel instead of two records in
// unrelated pages -- this is what the strided column passes care about.
inline void quantize(const costvolume_t &CC, int npix, const Plan &plan,
                     cost16 *dst)
{
   const int nd = plan.nd;
   const int ndp = plan.ndp;
   const int stride = 2*ndp;
   const float scale = plan.scale;
   const float ceiling = static_cast<float>(kSafeMax);
   const float kBig = 1e30f;
   #pragma omp parallel for schedule(static)
   for (int p = 0; p < npix; ++p) {
      const float *src = CC[p].data;
      cost16 *out = dst + static_cast<size_t>(p)*stride;
      for (int k = 0; k < nd; ++k) {
         const float v = src[k];
         float s = v * scale + 0.5f;
         if (!(s >= 0.0f)) s = 0.0f;          // also catches NaN
         if (s > ceiling) s = ceiling;
         // Non-finite costs become the saturating infinity marker.  Saturating
         // arithmetic then propagates them exactly like the float code does.
         out[k] = (v <= kBig) ? static_cast<cost16>(static_cast<int>(s))
                              : static_cast<cost16>(kInf);
      }
      // Padding labels behave like out-of-range hypotheses: they are the
      // 0xFFFF sentinel that the o+1 look-up of the last real label needs.
      for (int k = nd; k < ndp; ++k) out[k] = static_cast<cost16>(kInf);
      // The accumulator half is not cleared: the first pass stores into it.
   }
}

/*--------------------------------------------------- result kept for refine --*/

// The aggregated volume stays in fixed point.  Materializing a second 100 MB
// float copy only to read four labels per pixel during the sub-pixel fit is
// pure memory traffic, so the fit reads this instead.
struct Result {
   bool valid;
   const cost16 *volume;
   int npix, nd, ndp, vstride, dmin, mult;
   float inv_scale;

   Result() : valid(false), volume(NULL), npix(0), nd(0), ndp(0), vstride(0),
              dmin(0), mult(1), inv_scale(1.0f) {}
};

inline Result &result()
{
   static Result value;
   return value;
}

// Aggregated cost of label index k at pixel i, in the units of the float path.
inline float aggregated(const Result &r, int i, int k)
{
   const cost16 *const c = r.volume + static_cast<size_t>(i)*r.vstride;
   if (c[k] == static_cast<cost16>(kInf)) return INFINITY;
   return static_cast<float>(r.mult*static_cast<int>(c[k])
                             + static_cast<int>(c[r.ndp + k])) * r.inv_scale;
}

/*------------------------------------------------------- direction layout --*/

// Map a neighbour offset expressed in image coordinates to the scan
// coordinates (line, position) used by the diagonal wavefront.
struct ScanOffset { int dline; int dpos; };

inline ScanOffset to_scan(const Point &d, int row_major, int inc_x, int inc_y)
{
   const int sx = inc_x ? 1 : -1;
   const int sy = inc_y ? 1 : -1;
   ScanOffset o;
   if (row_major) {
      o.dpos = sx * static_cast<int>(d.x);
      o.dline = sy * static_cast<int>(d.y);
   } else {
      o.dpos = sy * static_cast<int>(d.y);
      o.dline = sx * static_cast<int>(d.x);
   }
   return o;
}

// The wavefront guarantees that line-1 runs exactly two positions ahead, so
// the only reachable neighbours are these four slots of a 4 deep ring.
inline bool offset_supported(const ScanOffset &o)
{
   if (o.dline == 0 && o.dpos == -1) return true;
   if (o.dline == -1 && (o.dpos == -1 || o.dpos == 0 || o.dpos == 1)) return true;
   return false;
}

} // namespace mgm_simd

#endif // MGM_SIMD_AGGREGATE_H_
