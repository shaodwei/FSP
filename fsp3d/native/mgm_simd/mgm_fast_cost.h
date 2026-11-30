#ifndef MGM_FAST_COST_H_
#define MGM_FAST_COST_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace mgm_fast_cost {

inline unsigned popcount64(uint64_t value)
{
#if defined(__GNUC__) || defined(__clang__)
   return static_cast<unsigned>(__builtin_popcountll(value));
#else
   unsigned count = 0;
   while (value) {
      value &= value - 1;
      ++count;
   }
   return count;
#endif
}

inline void clear_if_all_invalid(Dvec &costs)
{
   bool any_finite = false;
   for (int o = costs.min; o <= costs.max; ++o)
      if (std::isfinite(costs.data[o-costs.min])) {
         any_finite = true;
         break;
      }
   if (!any_finite)
      for (int o = costs.min; o <= costs.max; ++o)
         costs.data[o-costs.min] = 0.0f;
   costs.minval = INFINITY;
}

struct IntegralImage {
   int nx;
   int ny;
   int stride;
   int nch;
   std::vector<double> sum;
   std::vector<double> square;

   explicit IntegralImage(const Img &image)
      : nx(image.nx), ny(image.ny), stride(image.nx + 1), nch(image.nch),
        sum(static_cast<size_t>(image.nch) * (image.nx + 1) * (image.ny + 1), 0.0),
        square(static_cast<size_t>(image.nch) * (image.nx + 1) * (image.ny + 1), 0.0)
   {
      const size_t plane_size = static_cast<size_t>(stride) * (ny + 1);
      #pragma omp parallel for
      for (int channel = 0; channel < nch; ++channel) {
         double *sum_plane = sum.data() + channel * plane_size;
         double *square_plane = square.data() + channel * plane_size;
         const float *source = image.data.data() + channel * image.npix;
         for (int y = 0; y < ny; ++y) {
            double row_sum = 0.0;
            double row_square = 0.0;
            for (int x = 0; x < nx; ++x) {
               const double value = source[x + y*nx];
               row_sum += value;
               row_square += value * value;
               const size_t dst = static_cast<size_t>(y + 1) * stride + x + 1;
               sum_plane[dst] = sum_plane[dst - stride] + row_sum;
               square_plane[dst] = square_plane[dst - stride] + row_square;
            }
         }
      }
   }

   inline double box(const std::vector<double> &storage, int channel,
                     int x0, int y0, int x1, int y1) const
   {
      const size_t plane_size = static_cast<size_t>(stride) * (ny + 1);
      const double *plane = storage.data() + channel * plane_size;
      const size_t a = static_cast<size_t>(y0) * stride + x0;
      const size_t b = static_cast<size_t>(y0) * stride + x1 + 1;
      const size_t c = static_cast<size_t>(y1 + 1) * stride + x0;
      const size_t d = static_cast<size_t>(y1 + 1) * stride + x1 + 1;
      return plane[d] - plane[b] - plane[c] + plane[a];
   }
};

inline void fill_ncc_reference(costvolume_t &CC, const Img &u, const Img &v,
                               float truncDist)
{
   const float limit = truncDist * u.nch;
   #pragma omp parallel for
   for (int pidx = 0; pidx < u.npix; ++pidx) {
      const int x = pidx % u.nx;
      const int y = pidx / u.nx;
      const Point p(x, y);
      Dvec &costs = CC[pidx];
      bool any_finite = false;
      for (int disparity = costs.min; disparity <= costs.max; ++disparity) {
         const Point q = p + Point(disparity, 0);
         float value = limit;
         if (check_inside_image(q, v))
            value = computeC_clippedNCC(p, q, u, v);
         value = __min(value, limit);
         costs.data[disparity-costs.min] = value;
         if (std::isfinite(value)) any_finite = true;
      }
      if (!any_finite)
         for (int disparity = costs.min; disparity <= costs.max; ++disparity)
            costs.data[disparity-costs.min] = 0.0f;
      costs.minval = INFINITY;
   }
}

inline void fill_ncc(costvolume_t &CC, const Img &u, const Img &v,
                     float truncDist)
{
   // Small windows are already relatively cheap and are the public default.
   // Keep their historical floating-point evaluation order bit-for-bit.
   if (CENSUS_NCC_WIN() <= 5 || NCC_EXACT() != 0) {
      fill_ncc_reference(CC, u, v, truncDist);
      return;
   }
   const int radius = static_cast<int>(CENSUS_NCC_WIN()/2);
   const int side = 2*radius + 1;
   const double samples = static_cast<double>(side * side);
   const float limit = truncDist * u.nch;
   const IntegralImage iu(u);
   const IntegralImage iv(v);
   int global_min = CC[0].min;
   int global_max = CC[0].max;
   for (int p = 1; p < CC.npix; ++p) {
      global_min = std::min(global_min, CC[p].min);
      global_max = std::max(global_max, CC[p].max);
   }
   const int cross_stride = u.nx + 1;
   const size_t cross_size = static_cast<size_t>(cross_stride) * (u.ny + 1);

   #pragma omp parallel
   {
      std::vector<double> cross(cross_size, 0.0);
      #pragma omp for schedule(dynamic,1)
      for (int disparity = global_min; disparity <= global_max; ++disparity) {
         for (int y = 0; y < u.ny; ++y)
            for (int x = 0; x < u.nx; ++x) {
               Dvec &costs = CC[x + y*u.nx];
               if (disparity >= costs.min && disparity <= costs.max)
                  costs.data[disparity-costs.min] = 0.0f;
            }

         for (int channel = 0; channel < u.nch; ++channel) {
            std::fill(cross.begin(), cross.end(), 0.0);
            const float *left = u.data.data() + channel*u.npix;
            const float *right = v.data.data() + channel*v.npix;
            for (int y = 0; y < u.ny; ++y) {
               double row_sum = 0.0;
               for (int x = 0; x < u.nx; ++x) {
                  const int qx = x + disparity;
                  if (y < v.ny && qx >= 0 && qx < v.nx)
                     row_sum += static_cast<double>(left[x + y*u.nx]) * right[qx + y*v.nx];
                  const size_t dst = static_cast<size_t>(y + 1)*cross_stride + x + 1;
                  cross[dst] = cross[dst-cross_stride] + row_sum;
               }
            }

            const int y_end = std::min(u.ny, v.ny) - radius;
            for (int y = radius; y < y_end; ++y)
               for (int x = radius; x < u.nx-radius; ++x) {
                  const int qx = x + disparity;
                  if (qx < radius || qx >= v.nx-radius) continue;
                  Dvec &costs = CC[x + y*u.nx];
                  if (disparity < costs.min || disparity > costs.max) continue;
                  const int x0 = x-radius, x1 = x+radius;
                  const int y0 = y-radius, y1 = y+radius;
                  const int qx0 = qx-radius, qx1 = qx+radius;
                  const double sum1 = iu.box(iu.sum, channel, x0, y0, x1, y1);
                  const double sum2 = iv.box(iv.sum, channel, qx0, y0, qx1, y1);
                  const double square1 = iu.box(iu.square, channel, x0, y0, x1, y1);
                  const double square2 = iv.box(iv.square, channel, qx0, y0, qx1, y1);
                  const size_t a = static_cast<size_t>(y0)*cross_stride + x0;
                  const size_t b = static_cast<size_t>(y0)*cross_stride + x1 + 1;
                  const size_t c = static_cast<size_t>(y1 + 1)*cross_stride + x0;
                  const size_t d = static_cast<size_t>(y1 + 1)*cross_stride + x1 + 1;
                  const double product = cross[d] - cross[b] - cross[c] + cross[a];
                  const double mean1 = sum1 / samples;
                  const double mean2 = sum2 / samples;
                  const double variance_product =
                     (square1/samples - mean1*mean1) * (square2/samples - mean2*mean2);
                  const double correlation = (product/samples - mean1*mean2) /
                     std::sqrt(__max(0.0000001, variance_product));
                  costs.data[disparity-costs.min] += static_cast<float>(correlation);
               }
         }

         for (int y = 0; y < u.ny; ++y)
            for (int x = 0; x < u.nx; ++x) {
               Dvec &costs = CC[x + y*u.nx];
               if (disparity < costs.min || disparity > costs.max) continue;
               const int qx = x + disparity;
               const bool valid = y >= radius && y < std::min(u.ny, v.ny)-radius &&
                  x >= radius && x < u.nx-radius && qx >= radius && qx < v.nx-radius;
               float value = limit;
               if (valid) {
                  const float ncc = costs.data[disparity-costs.min];
                  const float clipped = u.nch - __max(0, __min(ncc, static_cast<float>(u.nch)));
                  value = __min(clipped*64, limit);
               }
               costs.data[disparity-costs.min] = value;
            }
      }
   }
   #pragma omp parallel for
   for (int p = 0; p < CC.npix; ++p) clear_if_all_invalid(CC[p]);
}

inline void build_census(const Img &image, int radius, int words,
                         std::vector<uint64_t> &descriptors)
{
   #pragma omp parallel for
   for (int p = 0; p < image.npix; ++p) {
      const int x = p % image.nx;
      const int y = p / image.nx;
      uint64_t *dst = descriptors.data() + static_cast<size_t>(p)*words;
      int bit = 0;
      for (int channel = 0; channel < image.nch; ++channel) {
         const float center = image.data[p + channel*image.npix];
         for (int dy = -radius; dy <= radius; ++dy)
            for (int dx = -radius; dx <= radius; ++dx) {
               if (dx == 0 && dy == 0) continue;
               const int xx = x + dx;
               const int yy = y + dy;
               if (xx >= 0 && xx < image.nx && yy >= 0 && yy < image.ny &&
                   center < image.data[xx + yy*image.nx + channel*image.npix])
                  dst[bit >> 6] |= uint64_t(1) << (bit & 63);
               ++bit;
            }
      }
   }
}

inline void fill_census(costvolume_t &CC, const Img &u, const Img &v,
                        float truncDist)
{
   const int radius = static_cast<int>(CENSUS_NCC_WIN()/2);
   const int side = 2*radius + 1;
   const int bits = u.nch * (side*side - 1);
   const int bytes = (bits + 7) / 8;
   const int packed_floats = (bytes + static_cast<int>(sizeof(float)) - 1) / sizeof(float);
   const int words = (bits + 63) / 64;
   std::vector<uint64_t> left(static_cast<size_t>(u.npix)*words, 0);
   std::vector<uint64_t> right(static_cast<size_t>(v.npix)*words, 0);
   build_census(u, radius, words, left);
   build_census(v, radius, words, right);
   const float limit = truncDist * packed_floats;

   #pragma omp parallel for
   for (int p = 0; p < u.npix; ++p) {
      const int x = p % u.nx;
      const int y = p / u.nx;
      Dvec &costs = CC[p];
      bool any_finite = false;
      for (int disparity = costs.min; disparity <= costs.max; ++disparity) {
         const int qx = x + disparity;
         float value = limit;
         if (y < v.ny && qx >= 0 && qx < v.nx) {
            const int q = qx + y*v.nx;
            unsigned distance = 0;
            const uint64_t *a = left.data() + static_cast<size_t>(p)*words;
            const uint64_t *b = right.data() + static_cast<size_t>(q)*words;
            for (int word = 0; word < words; ++word)
               distance += popcount64(a[word] ^ b[word]);
            value = __min(static_cast<float>(distance) / packed_floats, limit);
         }
         costs.data[disparity-costs.min] = value;
         if (std::isfinite(value)) any_finite = true;
      }
      if (!any_finite)
         for (int disparity = costs.min; disparity <= costs.max; ++disparity)
            costs.data[disparity-costs.min] = 0.0f;
      costs.minval = INFINITY;
   }
}

inline void fill_mi(costvolume_t &CC, const Img &u, const Img &v,
                    float truncDist)
{
   std::vector<unsigned char> left(u.npix);
   std::vector<unsigned char> right(v.npix);
   #pragma omp parallel for
   for (int p = 0; p < u.npix; ++p)
      left[p] = static_cast<unsigned char>(mgm_mi::intensity_bin(u, p));
   #pragma omp parallel for
   for (int p = 0; p < v.npix; ++p)
      right[p] = static_cast<unsigned char>(mgm_mi::intensity_bin(v, p));
   const float limit = truncDist * u.nch;
   const bool limit_finite = std::isfinite(limit) != 0;

   // Pre-scale and pre-truncate the whole 256x256 table once. Identical
   // arithmetic to the per-label version, just hoisted out of the inner loop.
   const int table_size = mgm_mi::kBins * mgm_mi::kBins;
   std::vector<float> table(table_size);
   const float channels = static_cast<float>(u.nch);
   #pragma omp parallel for
   for (int i = 0; i < table_size; ++i)
      table[i] = __min(mgm_mi::active_table.cost[i] * channels, limit);

   const int nx = u.nx;
   const int ny = u.ny;
   const unsigned char *const rbase = right.data();
   const float *const tbase = table.data();

   // Split the disparity range into the window where x+d lands inside the
   // target image and the two outside runs, so the inner loop reduces to
   // dst[k] = row[right[base+k]] -- a gather the compiler can vectorize.
   #pragma omp parallel for schedule(static)
   for (int y = 0; y < ny; ++y) {
      const bool row_inside = y < v.ny;
      for (int x = 0; x < nx; ++x) {
         const int p = x + y*nx;
         Dvec &costs = CC[p];
         const int dmin = costs.min, dmax = costs.max;
         float *const dst = costs.data;

         int lo = dmin, hi = dmax;
         if (!row_inside) { lo = 1; hi = 0; }         // empty window
         else {
            if (lo < -x) lo = -x;
            if (hi > v.nx - 1 - x) hi = v.nx - 1 - x;
         }

         for (int d = dmin; d < lo; ++d) dst[d-dmin] = limit;
         if (hi >= lo) {
            const float *const row = tbase + static_cast<int>(left[p])*mgm_mi::kBins;
            const unsigned char *const src = rbase + y*v.nx + x;
            for (int d = lo; d <= hi; ++d) dst[d-dmin] = row[src[d]];
         }
         for (int d = hi+1; d <= dmax; ++d) dst[d-dmin] = limit;

         // Table entries are finite by construction, so a hypothesis is finite
         // whenever it is inside the window or the truncation itself is finite.
         if (!limit_finite && hi < lo)
            for (int d = dmin; d <= dmax; ++d) dst[d-dmin] = 0.0f;
         costs.minval = INFINITY;
      }
   }
}

} // namespace mgm_fast_cost

#endif // MGM_FAST_COST_H_
