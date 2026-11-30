#include <cmath>
#include <cstdio>
#include <vector>

#include "smartparameter.h"
#include "img.h"
#include "mi_tools.h"

static double average_cost(const Img &a, const Img &b)
{
   double sum = 0.0;
   for (int i = 0; i < a.npix; ++i)
      sum += mgm_mi::cost(mgm_mi::intensity_bin(a, i),
                          mgm_mi::intensity_bin(b, i));
   return sum / a.npix;
}

static void require(bool condition, const char *message)
{
   if (!condition) {
      std::fprintf(stderr, "MI test failed: %s\n", message);
      std::exit(EXIT_FAILURE);
   }
}

int main()
{
   // Independent closed-form check of the entropy decomposition and sign.
   // With a unit kernel, C_MI(i,k) = -log(P(i,k)/(P1(i)P2(k))).
   std::vector<double> joint(mgm_mi::kBins*mgm_mi::kBins, 0.0);
   std::vector<double> marginal_a(mgm_mi::kBins, 0.0);
   std::vector<double> marginal_b(mgm_mi::kBins, 0.0);
   joint[0*mgm_mi::kBins + 0] = 0.4;
   joint[0*mgm_mi::kBins + 1] = 0.1;
   joint[1*mgm_mi::kBins + 0] = 0.1;
   joint[1*mgm_mi::kBins + 1] = 0.4;
   marginal_a[0] = marginal_a[1] = 0.5;
   marginal_b[0] = marginal_b[1] = 0.5;
   const std::vector<double> unit_kernel(1, 1.0);
   const std::vector<double> hj = mgm_mi::negative_entropy_terms_2d(joint, unit_kernel);
   const std::vector<double> ha = mgm_mi::negative_entropy_terms_1d(marginal_a, unit_kernel);
   const std::vector<double> hb = mgm_mi::negative_entropy_terms_1d(marginal_b, unit_kernel);
   const double raw_00 = hj[0] - ha[0] - hb[0];
   const double raw_01 = hj[1] - ha[0] - hb[1];
   require(std::fabs(raw_00 - (-std::log(0.4/0.25))) < 1e-12,
           "closed-form negative PMI for likely pair");
   require(std::fabs(raw_01 - (-std::log(0.1/0.25))) < 1e-12,
           "closed-form negative PMI for unlikely pair");
   require(raw_00 < raw_01, "MI cost sign (high information must be low cost)");

   const int repeats = 16;
   const int width = 256;
   Img left(width, repeats);
   Img identical(width, repeats);
   Img inverted(width, repeats);
   Img wrong(width, repeats);
   Img disparity(width, repeats);

   for (int y = 0; y < repeats; ++y)
      for (int x = 0; x < width; ++x) {
         const int p = x + y*width;
         left[p] = static_cast<float>(x);
         identical[p] = static_cast<float>(x);
         inverted[p] = static_cast<float>(255 - x);
         wrong[p] = static_cast<float>((x + 67) & 255);
         disparity[p] = 0.0f;
      }

   require(mgm_mi::build_lookup(left, identical, disparity), "identity lookup build");
   require(mgm_mi::active_table.correspondences == left.npix, "correspondence count");
   const double identity_correct = average_cost(left, identical);
   const double identity_wrong = average_cost(left, wrong);
   require(std::isfinite(identity_correct), "finite identity cost");
   require(identity_correct + 1.0 < identity_wrong, "identity mapping preference");

   // MI detects a deterministic nonlinear/radiometric mapping; it does not
   // incorrectly assume that corresponding intensities must be equal.
   require(mgm_mi::build_lookup(left, inverted, disparity), "inversion lookup build");
   const double inversion_correct = average_cost(left, inverted);
   const double inversion_wrong = average_cost(left, identical);
   require(inversion_correct + 1.0 < inversion_wrong, "radiometric inversion preference");

   // Rebuilding from identical data is deterministic.
   require(mgm_mi::build_lookup(left, identical, disparity), "determinism build one");
   const std::vector<float> first = mgm_mi::active_table.cost;
   require(mgm_mi::build_lookup(left, identical, disparity), "determinism build two");
   require(first == mgm_mi::active_table.cost, "deterministic lookup values");

   std::printf("MI tests passed: identity %.3f < %.3f, inversion %.3f < %.3f\n",
               identity_correct, identity_wrong,
               inversion_correct, inversion_wrong);
   return 0;
}
