/* Mutual-information matching cost for MGM.
 *
 * This follows the pixelwise MI construction of Hirschmuller (PAMI 2008,
 * Sec. 2.1): a disparity hypothesis supplies alleged correspondences, a
 * Parzen-smoothed joint intensity distribution is estimated, and the entropy
 * contributions are converted to a lookup table.  The table contains an
 * affine-scaled version of -mi(i,k), so a better match has a lower cost.
 */
#ifndef MI_TOOLS_H_
#define MI_TOOLS_H_

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

#include "img.h"

SMART_PARAMETER(MI_GAUSSIAN_SIGMA,1.0)
SMART_PARAMETER(MI_COST_SCALE,8.0)
SMART_PARAMETER(MI_COST_MAX,64.0)

namespace mgm_mi {

static const int kBins = 256;

struct LookupTable {
   std::vector<float> cost;
   long correspondences;
   float raw_min;
   float raw_max;
   bool ready;

   LookupTable() : cost(kBins*kBins, 0.0f), correspondences(0),
                   raw_min(0.0f), raw_max(0.0f), ready(false) {}
};

// This executable is built as one C++ translation unit, so the table is
// process-local. It is written before and read during each parallel fill.
static LookupTable active_table;

inline int intensity_bin(const Img &im, int pixel)
{
   double y;
   if (im.nch >= 3) {
      // iio supplies RGB planes. ITU-R BT.601 luma preserves the 8-bit range.
      y = 0.299 * im.data[pixel]
        + 0.587 * im.data[pixel + im.npix]
        + 0.114 * im.data[pixel + 2*im.npix];
   } else {
      y = im.data[pixel];
   }
   if (!std::isfinite(y)) return 0;
   int b = static_cast<int>(std::floor(y + 0.5));
   return std::max(0, std::min(kBins - 1, b));
}

inline std::vector<double> gaussian_kernel(double sigma)
{
   if (!(sigma > 0.0) || !std::isfinite(sigma)) sigma = 1.0;
   const int radius = 3; // 7 samples, as suggested by Hirschmuller.
   std::vector<double> kernel(2*radius + 1);
   double sum = 0.0;
   for (int i = -radius; i <= radius; ++i) {
      kernel[i + radius] = std::exp(-0.5 * i*i / (sigma*sigma));
      sum += kernel[i + radius];
   }
   for (size_t i = 0; i < kernel.size(); ++i) kernel[i] /= sum;
   return kernel;
}

inline std::vector<double> convolve_1d(const std::vector<double> &src,
                                       const std::vector<double> &kernel)
{
   const int radius = static_cast<int>(kernel.size()/2);
   std::vector<double> dst(kBins, 0.0);
   for (int i = 0; i < kBins; ++i)
      for (int k = -radius; k <= radius; ++k) {
         // Replication avoids losing probability mass at intensity 0/255.
         const int ii = std::max(0, std::min(kBins - 1, i + k));
         dst[i] += kernel[k + radius] * src[ii];
      }
   return dst;
}

inline std::vector<double> convolve_2d(const std::vector<double> &src,
                                       const std::vector<double> &kernel)
{
   const int radius = static_cast<int>(kernel.size()/2);
   std::vector<double> tmp(kBins*kBins, 0.0);
   std::vector<double> dst(kBins*kBins, 0.0);
   for (int i = 0; i < kBins; ++i)
      for (int j = 0; j < kBins; ++j)
         for (int k = -radius; k <= radius; ++k) {
            const int jj = std::max(0, std::min(kBins - 1, j + k));
            tmp[i*kBins + j] += kernel[k + radius] * src[i*kBins + jj];
         }
   for (int i = 0; i < kBins; ++i)
      for (int j = 0; j < kBins; ++j)
         for (int k = -radius; k <= radius; ++k) {
            const int ii = std::max(0, std::min(kBins - 1, i + k));
            dst[i*kBins + j] += kernel[k + radius] * tmp[ii*kBins + j];
         }
   return dst;
}

inline std::vector<double> negative_entropy_terms_1d(
      const std::vector<double> &probability,
      const std::vector<double> &kernel)
{
   // Small but not subnormal: an excessively tiny floor makes bins absent
   // from both marginals dominate the affine offset without adding evidence.
   const double epsilon = 1e-12;
   std::vector<double> smooth = convolve_1d(probability, kernel);
   for (int i = 0; i < kBins; ++i)
      smooth[i] = std::log(std::max(epsilon, smooth[i]));
   smooth = convolve_1d(smooth, kernel);
   for (int i = 0; i < kBins; ++i) smooth[i] = -smooth[i];
   return smooth;
}

inline std::vector<double> negative_entropy_terms_2d(
      const std::vector<double> &probability,
      const std::vector<double> &kernel)
{
   const double epsilon = 1e-12;
   std::vector<double> smooth = convolve_2d(probability, kernel);
   for (int i = 0; i < kBins*kBins; ++i)
      smooth[i] = std::log(std::max(epsilon, smooth[i]));
   smooth = convolve_2d(smooth, kernel);
   for (int i = 0; i < kBins*kBins; ++i) smooth[i] = -smooth[i];
   return smooth;
}

inline bool build_lookup(const Img &left, const Img &right,
                         const Img &initial_disparity)
{
   active_table = LookupTable();
   if (left.nx != initial_disparity.nx ||
       left.ny != initial_disparity.ny || left.ny != right.ny)
      return false;

   // Exclude multiply mapped target pixels. They arise at occlusions and must
   // not bias the corresponding-parts probability distribution.
   std::vector<unsigned short> target_count(right.npix, 0);
   for (int y = 0; y < left.ny; ++y)
      for (int x = 0; x < left.nx; ++x) {
         const int p = x + y*left.nx;
         const float d = initial_disparity.data[p];
         if (!std::isfinite(d)) continue;
         const int qx = static_cast<int>(std::floor(x + d + 0.5f));
         if (qx < 0 || qx >= right.nx) continue;
         const int q = qx + y*right.nx;
         if (target_count[q] != std::numeric_limits<unsigned short>::max())
            ++target_count[q];
      }

   std::vector<double> joint(kBins*kBins, 0.0);
   for (int y = 0; y < left.ny; ++y)
      for (int x = 0; x < left.nx; ++x) {
         const int p = x + y*left.nx;
         const float d = initial_disparity.data[p];
         if (!std::isfinite(d)) continue;
         const int qx = static_cast<int>(std::floor(x + d + 0.5f));
         if (qx < 0 || qx >= right.nx) continue;
         const int q = qx + y*right.nx;
         if (target_count[q] != 1) continue;
         const int a = intensity_bin(left, p);
         const int b = intensity_bin(right, q);
         joint[a*kBins + b] += 1.0;
         ++active_table.correspondences;
      }

   if (active_table.correspondences < 2) return false;
   const double inv_n = 1.0 / active_table.correspondences;
   for (size_t i = 0; i < joint.size(); ++i) joint[i] *= inv_n;

   std::vector<double> marginal_left(kBins, 0.0);
   std::vector<double> marginal_right(kBins, 0.0);
   for (int a = 0; a < kBins; ++a)
      for (int b = 0; b < kBins; ++b) {
         const double p = joint[a*kBins + b];
         marginal_left[a] += p;
         marginal_right[b] += p;
      }

   const std::vector<double> kernel = gaussian_kernel(MI_GAUSSIAN_SIGMA());
   const std::vector<double> h_joint = negative_entropy_terms_2d(joint, kernel);
   const std::vector<double> h_left = negative_entropy_terms_1d(marginal_left, kernel);
   const std::vector<double> h_right = negative_entropy_terms_1d(marginal_right, kernel);
   const std::vector<double> support_left = convolve_1d(marginal_left, kernel);
   const std::vector<double> support_right = convolve_1d(marginal_right, kernel);
   const double support_floor = std::max(1e-12, 0.5 * inv_n);

   std::vector<double> raw(kBins*kBins, 0.0);
   double raw_min = std::numeric_limits<double>::infinity();
   double raw_max = -std::numeric_limits<double>::infinity();
   for (int a = 0; a < kBins; ++a)
      for (int b = 0; b < kBins; ++b) {
         // C_MI = -mi = h_joint - h_left - h_right. The common 1/n
         // factor from the paper is omitted (equivalent positive scaling).
         const int idx = a*kBins + b;
         raw[idx] = h_joint[idx] - h_left[a] - h_right[b];
         // Only bins represented in both corresponding image parts can define
         // the irrelevant global additive offset. Unsupported marginal bins
         // are assigned the maximum cost below.
         if (support_left[a] >= support_floor && support_right[b] >= support_floor) {
            raw_min = std::min(raw_min, raw[idx]);
            raw_max = std::max(raw_max, raw[idx]);
         }
      }

   const double scale = std::max(0.0, MI_COST_SCALE());
   const double maximum = std::max(0.0, MI_COST_MAX());
   for (int a = 0; a < kBins; ++a)
      for (int b = 0; b < kBins; ++b) {
         const int i = a*kBins + b;
         if (support_left[a] < support_floor || support_right[b] < support_floor) {
            active_table.cost[i] = static_cast<float>(maximum);
         } else {
            // A global additive constant does not change the minimizing disparity.
            const double shifted = scale * (raw[i] - raw_min);
            active_table.cost[i] = static_cast<float>(std::min(maximum, shifted));
         }
      }
   active_table.raw_min = static_cast<float>(raw_min);
   active_table.raw_max = static_cast<float>(raw_max);
   active_table.ready = true;
   return true;
}

inline float cost(int left_bin, int right_bin)
{
   if (!active_table.ready) return std::numeric_limits<float>::infinity();
   return active_table.cost[left_bin*kBins + right_bin];
}

} // namespace mgm_mi

#endif // MI_TOOLS_H_
