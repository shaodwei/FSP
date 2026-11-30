#pragma once

#include "rpctri_turbo/triangulation.hpp"

#include <cstddef>

namespace rpctri_turbo {

// Camera coefficients rearranged for four-lane evaluation.
//
// `value[i]` holds term i of the four polynomials in lane order
// (line_num, line_den, samp_num, samp_den), so one vector multiply-add per term
// advances all four polynomials.
//
// Every partial derivative of the 20-term cubic basis is, term by term, one of
// the ten quadratic monomials p[0..9] scaled by 1, 2 or 3. `grad_x/y/z` hold
// the coefficients gathered in that permuted order with the constant factor
// folded in, so each derivative costs 10 vector multiply-adds instead of 20,
// skips the ten structural zeros, and reads its monomials straight out of the
// value basis with no extra work.
struct alignas(32) PackedCamera {
    alignas(32) double value[20][4];
    alignas(32) double grad_x[10][4];
    alignas(32) double grad_y[10][4];
    alignas(32) double grad_z[10][4];
    // (1/lon_scale, 1/lat_scale, 1/height_scale, 0), combined with the per-point
    // metric factors to convert the Jacobian to local metres in one multiply.
    alignas(32) double inv_scale[4];
    double lon_off, lat_off, height_off;
    double lon_scale, lat_scale, height_scale;
    double line_off, samp_off, line_scale, samp_scale;
    double domain[6];
};

// Non-zero terms of each partial derivative, in increasing basis order so the
// packed accumulation keeps the reference implementation's summation order.
inline constexpr int kGradXTerm[10] = {1, 4, 5, 7, 10, 11, 12, 13, 14, 17};
inline constexpr int kGradYTerm[10] = {2, 4, 6, 8, 10, 12, 14, 15, 16, 18};
inline constexpr int kGradZTerm[10] = {3, 5, 6, 9, 10, 13, 16, 17, 18, 19};

// Which quadratic monomial p[0..9] each of those terms differentiates to, and
// the constant it carries. p[0..9] = {1, x, y, z, xy, xz, yz, x^2, y^2, z^2}.
inline constexpr int kGradXSource[10] = {0, 2, 3, 1, 6, 7, 8, 9, 4, 5};
inline constexpr int kGradYSource[10] = {0, 1, 3, 2, 5, 4, 7, 8, 9, 6};
inline constexpr int kGradZSource[10] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
inline constexpr double kGradXFactor[10] = {1, 1, 1, 2, 1, 3, 1, 1, 2, 2};
inline constexpr double kGradYFactor[10] = {1, 1, 1, 2, 1, 2, 1, 3, 1, 2};
inline constexpr double kGradZFactor[10] = {1, 1, 1, 2, 1, 2, 2, 1, 1, 3};

void pack_camera(const Camera& camera, PackedCamera& packed);
void validate_camera(const Camera& camera);
void validate_options(const Options& options);

struct PairJob {
    const PackedCamera* left = nullptr;
    const PackedCamera* right = nullptr;
    const PairBatch* batch = nullptr;
    const Options* options = nullptr;
    const Output* output = nullptr;
};

struct MultiJob {
    const PackedCamera* cameras = nullptr;
    std::size_t views = 0;
    const MultiBatch* batch = nullptr;
    const Options* options = nullptr;
    const Output* output = nullptr;
};

namespace kernel_avx {
void solve_pair_range(const PairJob& job, std::size_t begin, std::size_t end);
void solve_multi_range(const MultiJob& job, std::size_t begin, std::size_t end);
ProjectionJacobian project_one(const PackedCamera& camera, const Vec3& xyz);
}  // namespace kernel_avx

namespace kernel_baseline {
void solve_pair_range(const PairJob& job, std::size_t begin, std::size_t end);
void solve_multi_range(const MultiJob& job, std::size_t begin, std::size_t end);
ProjectionJacobian project_one(const PackedCamera& camera, const Vec3& xyz);
}  // namespace kernel_baseline

bool cpu_has_avx();

}  // namespace rpctri_turbo
