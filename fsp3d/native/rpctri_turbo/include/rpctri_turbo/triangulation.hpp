#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

// rpctri_turbo: RPC forward-intersection core.
//
// Same mathematical contract as the rpctri Python/Numba reference: RPC00 90
// parameter layout, (longitude, latitude, height) ground coordinates, (column,
// row) image coordinates, a local metric Jacobian, column-scaled Levenberg-
// Marquardt damping and identical status/flag semantics.

namespace rpctri_turbo {

using Vec2 = std::array<double, 2>;
using Vec3 = std::array<double, 3>;

enum class Status : std::int8_t {
    Converged = 0,
    MaxIter = 1,
    InvalidInput = 2,
    Nonfinite = 3,
    IllConditioned = 4,
    InsufficientViews = 5,
    NoDescent = 6,
};

enum Flag : std::uint16_t {
    RpcDomainExtrapolation = 1,
    HeightAtBound = 2,
    RobustDownweighted = 4,
    WeakGeometry = 16,
};

struct Camera {
    // RPC00 layout: offsets/scales [0:10], then four 20-term coefficient blocks
    // in the order line_num, line_den, samp_num, samp_den.
    std::array<double, 90> coefficients{};
    // lon_min, lon_max, lat_min, lat_max, h_min, h_max.
    std::array<double, 6> valid_domain{};
};

struct Options {
    int max_iter = 25;
    int min_iter = 2;
    double reproj_tol_px = 1.0;
    double step_tol_m = 1e-3;
    double relative_cost_tol = 1e-8;
    double initial_damping = 1e-3;
    double damping_up = 10.0;
    double damping_down = 0.3;
    int max_trial_steps = 8;
    double max_horizontal_step_m = 1000.0;
    double max_vertical_step_m = 1000.0;
    double singularity_rcond = 1e-12;
    double max_condition = 1e8;
    double weak_condition = 1e3;
    bool parallel = true;
    // 0 means hardware_concurrency(). A value of 1 forces serial execution.
    unsigned thread_count = 0;
    // Multi-view only.
    bool huber = true;
    double huber_delta_px = 2.0;
    int min_views = 2;
};

struct Result {
    Vec3 xyz{NAN, NAN, NAN};
    Status status = Status::InvalidInput;
    int iterations = 0;
    double reprojection_rmse = NAN;
    double max_residual = NAN;
    double condition = INFINITY;
    int n_views = 0;
    std::uint16_t flags = 0;
};

struct ProjectionJacobian {
    Vec2 image{NAN, NAN};
    std::array<std::array<double, 3>, 2> jacobian{};
    bool finite = false;
};

// A strided view over one batch input. `stride` counts doubles between
// consecutive points; the components inside one point are contiguous.
// A null `data` means "argument not supplied".
struct Span {
    const double* data = nullptr;
    std::ptrdiff_t stride = 0;

    const double* at(std::size_t index) const {
        return data + static_cast<std::ptrdiff_t>(index) * stride;
    }
};

// Destination arrays, one entry per point. Any pointer may be null to skip
// that output. `xyz` holds three doubles per point.
struct Output {
    double* xyz = nullptr;
    std::int8_t* status = nullptr;
    std::int32_t* iterations = nullptr;
    double* reprojection_rmse = nullptr;
    double* max_residual = nullptr;
    double* condition = nullptr;
    std::int16_t* n_views = nullptr;
    std::uint16_t* flags = nullptr;
};

struct PairBatch {
    Span left;           // 2 doubles per point, (column, row)
    Span right;          // 2 doubles per point
    Span initial;        // 3 doubles per point
    Span weights;        // optional, 2 doubles per point
    Span height_bounds;  // optional, 2 doubles per point
    std::size_t count = 0;
};

struct MultiBatch {
    const Camera* cameras = nullptr;
    std::size_t views = 0;
    Span observations;   // 2 * views doubles per point, view-major inside a point
    // Optional, `views` bytes per point. When null every view whose observation
    // is finite takes part, which is what the reference default does.
    const std::uint8_t* mask = nullptr;
    std::ptrdiff_t mask_stride = 0;
    Span initial;        // 3 doubles per point
    Span weights;        // optional, `views` doubles per point
    Span height_bounds;  // optional, 2 doubles per point
    std::size_t count = 0;
};

// Batch entry points. Throw std::invalid_argument on malformed options or
// cameras; per-point problems are reported through Status instead.
void triangulate_pair(const Camera& left, const Camera& right,
                      const PairBatch& batch, const Options& options,
                      const Output& output);

void triangulate_multi(const MultiBatch& batch, const Options& options,
                       const Output& output);

// Convenience wrappers for C++ callers and tests.
Result triangulate_pair_point(const Camera& left, const Camera& right,
                              const Vec2& observed_left, const Vec2& observed_right,
                              const Vec3& initial,
                              const Vec2& weights = Vec2{1.0, 1.0},
                              const Vec2* height_bounds = nullptr,
                              const Options& options = Options{});

std::vector<Result> triangulate_pair_batch(const Camera& left, const Camera& right,
                                           const std::vector<Vec2>& observed_left,
                                           const std::vector<Vec2>& observed_right,
                                           const std::vector<Vec3>& initial,
                                           const std::vector<Vec2>& weights = {},
                                           const std::vector<Vec2>& height_bounds = {},
                                           const Options& options = Options{});

// observations, mask and weights are row-major: point * view + view.
std::vector<Result> triangulate_multi_batch(const std::vector<Camera>& cameras,
                                            const std::vector<Vec2>& observations,
                                            const std::vector<std::uint8_t>& mask,
                                            const std::vector<Vec3>& initial,
                                            const std::vector<double>& weights = {},
                                            const std::vector<Vec2>& height_bounds = {},
                                            const Options& options = Options{});

ProjectionJacobian project_with_jacobian(const Camera& camera, const Vec3& xyz);
Vec2 project(const Camera& camera, const Vec3& xyz);

// "avx" when the vector kernel is active, otherwise "baseline".
const char* active_kernel();
unsigned max_threads();

}  // namespace rpctri_turbo
