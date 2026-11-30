#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "smartparameter.h"

SMART_PARAMETER(TSGM_DEBUG,0)

#include "mgm_costvolume.h"

static void require(bool condition, const char *message)
{
   if (!condition) {
      std::fprintf(stderr, "Fast-cost test failed: %s\n", message);
      std::exit(EXIT_FAILURE);
   }
}

static costvolume_t reference_fill(Img &left, Img &right, Img &dmin, Img &dmax,
                                   cost_t cost, float truncation)
{
   costvolume_t result = allocate_costvolume(dmin, dmax);
   const float limit = truncation * left.nch;
   for (int y = 0; y < left.ny; ++y)
      for (int x = 0; x < left.nx; ++x) {
         const int pidx = x + y*left.nx;
         const Point p(x, y);
         bool any_finite = false;
         for (int d = result[pidx].min; d <= result[pidx].max; ++d) {
            const Point q = p + Point(d, 0);
            float value = limit;
            if (check_inside_image(q, right)) value = cost(p, q, left, right);
            value = __min(value, limit);
            result[pidx].data[d-result[pidx].min] = value;
            if (std::isfinite(value)) any_finite = true;
         }
         if (!any_finite)
            for (int d = result[pidx].min; d <= result[pidx].max; ++d)
               result[pidx].data[d-result[pidx].min] = 0.0f;
      }
   return result;
}

static float maximum_difference(const costvolume_t &a, const costvolume_t &b)
{
   require(a.npix == b.npix && a.ndata == b.ndata, "cost-volume shape");
   float maximum = 0.0f;
   for (int i = 0; i < a.ndata; ++i) {
      if (std::isfinite(a.alldata[i]) != std::isfinite(b.alldata[i]))
         return INFINITY;
      if (std::isfinite(a.alldata[i]))
         maximum = std::max(maximum, std::fabs(a.alldata[i] - b.alldata[i]));
   }
   return maximum;
}

int main()
{
   const int width = 40;
   const int height = 28;
   Img left(width, height, 3);
   Img right(width, height, 3);
   Img dmin(width, height);
   Img dmax(width, height);
   Img alleged(width, height);
   for (int y = 0; y < height; ++y)
      for (int x = 0; x < width; ++x) {
         const int p = x + y*width;
         for (int c = 0; c < 3; ++c) {
            left.data[p + c*left.npix] = static_cast<float>((17*x + 11*y + 29*c + x*y) & 255);
            right.data[p + c*right.npix] = static_cast<float>((13*x + 7*y + 31*c + (x+2)*y) & 255);
         }
         dmin[p] = -5;
         dmax[p] = 0;
         alleged[p] = 0;
      }

   const float truncation = 64.0f;

   costvolume_t ncc_reference = reference_fill(
      left, right, dmin, dmax, computeC_clippedNCC, truncation);
   costvolume_t ncc_fast = allocate_costvolume(dmin, dmax);
   mgm_fast_cost::fill_ncc(ncc_fast, left, right, truncation);
   const float ncc_difference = maximum_difference(ncc_reference, ncc_fast);
   require(ncc_difference < 0.05f, "NCC integral-image tolerance");

   const int radius = static_cast<int>(CENSUS_NCC_WIN()/2);
   Img census_left = census_transform(left, radius);
   Img census_right = census_transform(right, radius);
   costvolume_t census_reference = reference_fill(
      census_left, census_right, dmin, dmax,
      computeC_census_on_preprocessed_images, truncation);
   costvolume_t census_fast = allocate_costvolume(dmin, dmax);
   mgm_fast_cost::fill_census(census_fast, left, right, truncation);
   require(maximum_difference(census_reference, census_fast) == 0.0f,
           "Census exact equivalence");

   require(mgm_mi::build_lookup(left, right, alleged), "MI lookup");
   costvolume_t mi_reference = reference_fill(
      left, right, dmin, dmax, computeC_MI, truncation);
   costvolume_t mi_fast = allocate_costvolume(dmin, dmax);
   mgm_fast_cost::fill_mi(mi_fast, left, right, truncation);
   require(maximum_difference(mi_reference, mi_fast) == 0.0f,
           "MI exact equivalence");

   std::printf("Fast-cost tests passed: NCC max cost delta %.6g, Census/MI exact\n",
               ncc_difference);
   return 0;
}
