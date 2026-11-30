/* Driver of the SIMD / fixed-point MGM path aggregation.
 *
 * Must be included after Pass_setup and costvolume_t are visible, i.e. from
 * mgm_core.cc.  See mgm_simd_aggregate.h for the design notes.
 */
#ifndef MGM_SIMD_PASS_H_
#define MGM_SIMD_PASS_H_

#include "mgm_simd_aggregate.h"

namespace mgm_simd {

#ifdef DVEC_ALLOCATION_HACK

inline size_t slot_offset(int line, int pos, int lb_stride)
{
   return (static_cast<size_t>(line)*kRing + static_cast<size_t>(pos & (kRing-1)))
          * static_cast<size_t>(lb_stride) + kHeadPad;
}

// The cached minima are written once per pixel by the thread that owns the
// scan line. Adjacent lines belong to different threads, so give each line a
// full cache line of its own instead of packing four ints per line.
static const int kMinStride = 16;   // ints, = 64 bytes

inline int slot_min_index(int line, int pos)
{
   return line*kMinStride + (pos & (kRing-1));
}

inline void report(const char *message)
{
   if (TSGM_DEBUG()) printf("mgm-simd: %s\n", message);
}

// Returns false when the configuration is outside the fast path, in which case
// nothing has been written and the caller must run the reference implementation.
inline bool aggregate(costvolume_t &CC, const struct Img &dminI,
                      struct Img *out, struct Img *outcost,
                      float P1, float P2, int NDIR, int MGM,
                      int SGM_FIX_OVERCOUNT,
                      const std::vector<Pass_setup> &direct)
{
   result().valid = false;
   if (!MGM_SIMD_AGG()) return false;
   if (NDIR < 1 || NDIR > static_cast<int>(direct.size())) return false;

   const int nx = dminI.nx;
   const int ny = dminI.ny;
   const int npix = nx*ny;
   if (npix <= 0) return false;

   // Every pass must map its four neighbours onto the four ring slots that the
   // diagonal wavefront keeps alive.  This holds for the eight shipped passes.
   // Checked before anything expensive, so an unsupported pass table costs
   // nothing more than falling straight through to the reference code.
   std::vector<ScanOffset> offsets(static_cast<size_t>(NDIR)*4);
   for (int pass = 0; pass < NDIR; ++pass) {
      const Pass_setup &dir = direct[pass];
      const Point neighbours[4] = {dir.dir1, dir.dir2, dir.dir3, dir.dir4};
      for (int k = 0; k < 4; ++k) {
         const ScanOffset o = to_scan(neighbours[k], dir.row_major,
                                      dir.inc_x, dir.inc_y);
         if (!offset_supported(o)) {
            report("a pass direction does not fit the wavefront ring");
            return false;
         }
         offsets[static_cast<size_t>(pass)*4 + k] = o;
      }
   }

   const mgm_profile::time_point plan_start = mgm_profile::now();
   Plan plan = make_plan(CC, npix, P1, P2, NDIR, MGM, SGM_FIX_OVERCOUNT);
   if (!plan.usable) { report(plan.reason); return false; }

   kernel_fn kernel_first = select_kernel(plan.kind, MGM, true);
   kernel_fn kernel_next = select_kernel(plan.kind, MGM, false);
   if (!kernel_first || !kernel_next) {
      report("no kernel for this regularity level");
      return false;
   }

   const int nd = plan.nd;
   const int ndp = plan.ndp;
   const int vstride = 2*ndp;   // [ quantized costs | direction accumulator ]
   const size_t volume = static_cast<size_t>(npix) * vstride;

   // Kept alive between calls: the MI / TSGM iterations reuse the same
   // geometry, and re-faulting these buffers costs more than the pass itself.
   static Buffer16 interleaved;
   static Buffer16 ring;
   if (!interleaved.allocate(volume)) {
      report("fixed point volume allocation failed");
      return false;
   }
   mgm_profile::emit("simd_plan", plan_start, npix,
                     static_cast<long long>(volume));
   const mgm_profile::time_point quantize_start = mgm_profile::now();
   quantize(CC, npix, plan, interleaved.ptr);
   mgm_profile::emit("simd_quantize", quantize_start, npix,
                     static_cast<long long>(volume));

   if (TSGM_DEBUG())
      printf("mgm-simd: kernel=%s labels=%d padded=%d scale=%d P1q=%d P2q=%d\n",
             kernel_name(plan.kind), nd, ndp, 1 << plan.shift, plan.P1q, plan.P2q);

   // Ring buffer: 4 consecutive positions of every scan line.  This replaces
   // the full second cost volume that the reference implementation uses for Lr.
   const int lines_max = nx > ny ? nx : ny;
   const int lb_stride = round_up(kHeadPad + ndp + kTailPad, 32);
   if (!ring.allocate(static_cast<size_t>(lines_max)*kRing*lb_stride)) {
      report("ring buffer allocation failed");
      return false;
   }
   // The head and tail sentinels are written once and never touched again:
   // they are what makes the o-1 / o+1 look-ups branch free.
   std::fill(ring.ptr, ring.ptr + ring.count, static_cast<cost16>(kInf));
   std::vector<int> ring_min(static_cast<size_t>(lines_max)*kMinStride, kInf);

   cost16 *const vol = interleaved.ptr;
   cost16 *const rbuf = ring.ptr;
   int *const rmin = ring_min.data();
   const int P1q = plan.P1q;
   const int P2q = plan.P2q;

   for (int pass = 0; pass < NDIR; ++pass) {
      printf("%d", pass); fflush(stdout);
      const Pass_setup &dir = direct[pass];
      const bool first_pass = (pass == 0);
      const kernel_fn kernel = first_pass ? kernel_first : kernel_next;
      const ScanOffset o1 = offsets[static_cast<size_t>(pass)*4 + 0];
      const ScanOffset o2 = offsets[static_cast<size_t>(pass)*4 + 1];
      const ScanOffset o3 = offsets[static_cast<size_t>(pass)*4 + 2];
      const ScanOffset o4 = offsets[static_cast<size_t>(pass)*4 + 3];

      int maxii = nx, maxjj = ny;
      if (!dir.row_major) { maxii = ny; maxjj = nx; }

      // Pixel index step of one position along a scan line.  Used to prefetch
      // the cost/accumulator rows the wavefront will reach two steps from now;
      // for the column-major passes that step is a full image row apart.
      const int pos_stride = dir.row_major ? (dir.inc_x ? 1 : -1)
                                           : (dir.inc_y ? nx : -nx);
      const int prefetch_ahead = MGM_SIMD_PREFETCH();

      const mgm_profile::time_point pass_start = mgm_profile::now();

      // One OpenMP team for the whole sweep; the implicit barrier of each
      // omp-for is what keeps the recurrence (and the ring) correct.
      #pragma omp parallel
      {
      for (int ii = 0; ii < maxii + 2*maxjj; ii++) {
      #pragma omp for schedule(static,1)
      for (int jj = 0; jj < maxjj; jj++)
      {
         const int t = ii - 2*jj;
         if (t < 0 || t >= maxii) continue;

         int x = t, y = jj;
         int maxnx = maxii, maxny = maxjj;
         if (!dir.row_major) {
            const int swap = x; x = y; y = swap;
            const int swapn = maxnx; maxnx = maxny; maxny = swapn;
         }
         if (dir.inc_x == 0) x = (maxnx-1)-x;
         if (dir.inc_y == 0) y = (maxny-1)-y;

         const Point p(static_cast<float>(x), static_cast<float>(y));
         const int pidx = x + y*nx;
         cost16 *const slot = rbuf + slot_offset(jj, t, lb_stride);
         cost16 *const record = vol + static_cast<size_t>(pidx)*vstride;
         const cost16 *const cpx = record;

         if (prefetch_ahead > 0) {
            const int ahead = pidx + prefetch_ahead*pos_stride;
            if (ahead >= 0 && ahead < npix)
               prefetch(vol + static_cast<size_t>(ahead)*vstride, vstride);
         }

         if (!check_inside_image(p + dir.dir1, dminI) ||
             !check_inside_image(p + dir.dir2, dminI) ||
             !check_inside_image(p + dir.dir3, dminI) ||
             !check_inside_image(p + dir.dir4, dminI)) {
            // Border pixel: the reference keeps Lr = CC here, which also means
            // it contributes nothing to the accumulated edge potentials.
            std::memcpy(slot, cpx, sizeof(cost16)*static_cast<size_t>(ndp));
            int m = kInf;
            for (int k = 0; k < ndp; ++k) if (slot[k] < m) m = slot[k];
            rmin[slot_min_index(jj, t)] = m;
            // The first pass is the one that initializes the accumulator, and
            // it skips this pixel, so clear its share here.
            if (first_pass)
               std::memset(record + ndp, 0, sizeof(cost16)*static_cast<size_t>(ndp));
            continue;
         }

         const cost16 *const L1 = rbuf + slot_offset(jj+o1.dline, t+o1.dpos, lb_stride);
         const cost16 *const L2 = rbuf + slot_offset(jj+o2.dline, t+o2.dpos, lb_stride);
         const cost16 *const L3 = rbuf + slot_offset(jj+o3.dline, t+o3.dpos, lb_stride);
         const cost16 *const L4 = rbuf + slot_offset(jj+o4.dline, t+o4.dpos, lb_stride);
         const int m1 = rmin[slot_min_index(jj+o1.dline, t+o1.dpos)];
         const int m2 = rmin[slot_min_index(jj+o2.dline, t+o2.dpos)];
         const int m3 = rmin[slot_min_index(jj+o3.dline, t+o3.dpos)];
         const int m4 = rmin[slot_min_index(jj+o4.dline, t+o4.dpos)];

         int produced = kInf;
         kernel(cpx, L1, m1, L2, m2, L3, m3, L4, m4,
                slot, record + ndp, ndp, P1q, P2q, &produced);
         rmin[slot_min_index(jj, t)] = produced;
      }
      }
      }

      mgm_profile::emit("simd_pass", pass_start, npix,
                        static_cast<long long>(volume), -1, pass);
   }

   // Winner takes all, straight on the fixed point data.
   //   with the overcounting fix:   S = C + sum_dir (L_dir - C)
   //   without it:                  S = NDIR*C + sum_dir (L_dir - C)
   // Both are algebraically identical to the reference accumulation, which
   // sums L over the directions and then subtracts (NDIR-1)*C.
   const mgm_profile::time_point wta_start = mgm_profile::now();
   const int mult = (SGM_FIX_OVERCOUNT == 1) ? 1 : NDIR;
   const float inv_scale = plan.inv_scale;
   const int dmin = plan.dmin;
   #pragma omp parallel for schedule(static)
   for (int i = 0; i < npix; i++) {
      const cost16 *const c = vol + static_cast<size_t>(i)*vstride;
      const cost16 *const a = c + ndp;
      int best = -1;
      int bestv = 0;
      for (int k = 0; k < nd; k++) {
         if (c[k] == static_cast<cost16>(kInf)) continue;
         const int value = mult*static_cast<int>(c[k]) + static_cast<int>(a[k]);
         if (best < 0 || value < bestv) { bestv = value; best = k; }
      }
      (*out)[i] = static_cast<float>(dmin + (best < 0 ? 0 : best));
      (*outcost)[i] = best < 0 ? INFINITY
                               : static_cast<float>(bestv) * inv_scale;
   }
   mgm_profile::emit("simd_wta", wta_start, npix, static_cast<long long>(volume));

   Result &r = result();
   r.volume = vol;
   r.npix = npix;
   r.nd = nd;
   r.ndp = ndp;
   r.vstride = vstride;
   r.dmin = dmin;
   r.mult = mult;
   r.inv_scale = inv_scale;
   r.valid = true;
   return true;
}

#else // DVEC_ALLOCATION_HACK

inline bool aggregate(costvolume_t &, const struct Img &, struct Img *,
                      struct Img *, float, float, int, int, int,
                      const std::vector<Pass_setup> &)
{
   return false;
}

#endif // DVEC_ALLOCATION_HACK

} // namespace mgm_simd

#endif // MGM_SIMD_PASS_H_
