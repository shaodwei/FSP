#include "internal.hpp"
#include "thread_pool.hpp"

#include <algorithm>
#include <stdexcept>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__i386__) || defined(__x86_64__)
#include <cpuid.h>
#include <immintrin.h>
#endif

namespace rpctri_turbo {
namespace {

// Points below these counts stay on the calling thread: waking workers costs
// more than the work itself.
constexpr std::size_t kPairParallelThreshold = 2048;
constexpr std::size_t kMultiParallelThreshold = 512;
constexpr std::size_t kPairGrain = 64;
constexpr std::size_t kMultiGrain = 32;

bool detect_avx() {
#if defined(__i386__) || defined(__x86_64__) || defined(_M_IX86) || defined(_M_X64)
    unsigned int registers[4] = {0, 0, 0, 0};
#if defined(_MSC_VER)
    int values[4];
    __cpuid(values, 0);
    if (values[0] < 1) return false;
    __cpuid(values, 1);
    for (int i = 0; i < 4; ++i) registers[i] = static_cast<unsigned int>(values[i]);
#else
    if (__get_cpuid_max(0, nullptr) < 1) return false;
    if (!__get_cpuid(1, &registers[0], &registers[1], &registers[2], &registers[3])) {
        return false;
    }
#endif
    const bool osxsave = (registers[2] & (1u << 27)) != 0;
    const bool avx = (registers[2] & (1u << 28)) != 0;
    if (!osxsave || !avx) return false;
#if defined(_MSC_VER)
    const unsigned long long xcr0 = _xgetbv(0);
#else
    unsigned int eax = 0, edx = 0;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    const unsigned long long xcr0 = (static_cast<unsigned long long>(edx) << 32) | eax;
#endif
    // XMM and YMM state must both be enabled by the OS.
    return (xcr0 & 0x6ull) == 0x6ull;
#else
    return false;
#endif
}

const bool kUseAvx = detect_avx();

void run_pair_chunk(void* context, std::size_t begin, std::size_t end) {
    const PairJob& job = *static_cast<const PairJob*>(context);
    if (kUseAvx) {
        kernel_avx::solve_pair_range(job, begin, end);
    } else {
        kernel_baseline::solve_pair_range(job, begin, end);
    }
}

void run_multi_chunk(void* context, std::size_t begin, std::size_t end) {
    const MultiJob& job = *static_cast<const MultiJob*>(context);
    if (kUseAvx) {
        kernel_avx::solve_multi_range(job, begin, end);
    } else {
        kernel_baseline::solve_multi_range(job, begin, end);
    }
}

unsigned effective_threads(const Options& options, std::size_t count,
                           std::size_t threshold) {
    if (!options.parallel || count < threshold) return 1;
    unsigned requested = options.thread_count == 0
                             ? ThreadPool::instance().hardware_threads()
                             : options.thread_count;
    requested = std::max(1u, requested);
    if (static_cast<std::size_t>(requested) > count) {
        requested = static_cast<unsigned>(count);
    }
    return requested;
}

}  // namespace

void validate_options(const Options& options) {
    if (options.max_iter < 1 || options.max_iter >= 50 || options.min_iter < 0 ||
        options.min_iter > options.max_iter || options.max_trial_steps < 1 ||
        options.min_views < 2) {
        throw std::invalid_argument("invalid iteration or view options");
    }
    const double positive[] = {
        options.reproj_tol_px,        options.step_tol_m,
        options.relative_cost_tol,    options.initial_damping,
        options.max_horizontal_step_m, options.max_vertical_step_m,
        options.singularity_rcond,    options.max_condition,
        options.weak_condition,       options.huber_delta_px,
    };
    for (const double value : positive) {
        if (!std::isfinite(value) || value <= 0.0) {
            throw std::invalid_argument("options must be finite and positive");
        }
    }
    if (!std::isfinite(options.damping_up) || options.damping_up <= 1.0 ||
        !std::isfinite(options.damping_down) || options.damping_down <= 0.0 ||
        options.damping_down >= 1.0 || options.weak_condition > options.max_condition) {
        throw std::invalid_argument("invalid damping or condition options");
    }
}

void validate_camera(const Camera& camera) {
    for (const double value : camera.coefficients) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("camera contains non-finite coefficients");
        }
    }
    for (const double value : camera.valid_domain) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("camera contains non-finite domain limits");
        }
    }
    for (const int index : {5, 6, 7, 8, 9}) {
        if (camera.coefficients[static_cast<std::size_t>(index)] == 0.0) {
            throw std::invalid_argument("camera normalization scale is zero");
        }
    }
}

void pack_camera(const Camera& camera, PackedCamera& packed) {
    const double* c = camera.coefficients.data();
    const int blocks[4] = {10, 30, 50, 70};  // line_num, line_den, samp_num, samp_den
    for (int term = 0; term < 20; ++term) {
        for (int lane = 0; lane < 4; ++lane) {
            packed.value[term][lane] = c[blocks[lane] + term];
        }
    }
    for (int term = 0; term < 10; ++term) {
        for (int lane = 0; lane < 4; ++lane) {
            packed.grad_x[term][lane] = c[blocks[lane] + kGradXTerm[term]] * kGradXFactor[term];
            packed.grad_y[term][lane] = c[blocks[lane] + kGradYTerm[term]] * kGradYFactor[term];
            packed.grad_z[term][lane] = c[blocks[lane] + kGradZTerm[term]] * kGradZFactor[term];
        }
    }
    packed.line_off = c[0];
    packed.samp_off = c[1];
    packed.lat_off = c[2];
    packed.lon_off = c[3];
    packed.height_off = c[4];
    packed.line_scale = c[5];
    packed.samp_scale = c[6];
    packed.lat_scale = c[7];
    packed.lon_scale = c[8];
    packed.height_scale = c[9];
    packed.inv_scale[0] = 1.0 / packed.lon_scale;
    packed.inv_scale[1] = 1.0 / packed.lat_scale;
    packed.inv_scale[2] = 1.0 / packed.height_scale;
    packed.inv_scale[3] = 0.0;
    for (int i = 0; i < 6; ++i) packed.domain[i] = camera.valid_domain[static_cast<std::size_t>(i)];
}

bool cpu_has_avx() { return kUseAvx; }

const char* active_kernel() { return kUseAvx ? "avx" : "baseline"; }

unsigned max_threads() { return ThreadPool::instance().hardware_threads(); }

void triangulate_pair(const Camera& left, const Camera& right, const PairBatch& batch,
                      const Options& options, const Output& output) {
    validate_options(options);
    validate_camera(left);
    validate_camera(right);
    if (batch.count == 0) return;
    if (batch.left.data == nullptr || batch.right.data == nullptr ||
        batch.initial.data == nullptr) {
        throw std::invalid_argument("pair batch requires observations and initial values");
    }
    PackedCamera packed[2];
    pack_camera(left, packed[0]);
    pack_camera(right, packed[1]);

    PairJob job;
    job.left = &packed[0];
    job.right = &packed[1];
    job.batch = &batch;
    job.options = &options;
    job.output = &output;

    const unsigned threads =
        effective_threads(options, batch.count, kPairParallelThreshold);
    ThreadPool::instance().run(&run_pair_chunk, &job, batch.count, threads, kPairGrain);
}

void triangulate_multi(const MultiBatch& batch, const Options& options,
                       const Output& output) {
    validate_options(options);
    if (batch.views < 2 || batch.cameras == nullptr) {
        throw std::invalid_argument("at least two cameras are required");
    }
    for (std::size_t view = 0; view < batch.views; ++view) {
        validate_camera(batch.cameras[view]);
    }
    if (batch.count == 0) return;
    if (batch.observations.data == nullptr || batch.initial.data == nullptr) {
        throw std::invalid_argument("multi batch requires observations and initial values");
    }
    std::vector<PackedCamera> packed(batch.views);
    for (std::size_t view = 0; view < batch.views; ++view) {
        pack_camera(batch.cameras[view], packed[view]);
    }

    MultiJob job;
    job.cameras = packed.data();
    job.views = batch.views;
    job.batch = &batch;
    job.options = &options;
    job.output = &output;

    const unsigned threads =
        effective_threads(options, batch.count, kMultiParallelThreshold);
    ThreadPool::instance().run(&run_multi_chunk, &job, batch.count, threads, kMultiGrain);
}

// ---------------------------------------------------------------------------
// std::vector convenience layer
// ---------------------------------------------------------------------------

namespace {

Output vector_output(std::vector<double>& xyz, std::vector<std::int8_t>& status,
                     std::vector<std::int32_t>& iterations, std::vector<double>& rmse,
                     std::vector<double>& max_residual, std::vector<double>& condition,
                     std::vector<std::int16_t>& n_views,
                     std::vector<std::uint16_t>& flags) {
    Output output;
    output.xyz = xyz.data();
    output.status = status.data();
    output.iterations = iterations.data();
    output.reprojection_rmse = rmse.data();
    output.max_residual = max_residual.data();
    output.condition = condition.data();
    output.n_views = n_views.data();
    output.flags = flags.data();
    return output;
}

std::vector<Result> collect(std::size_t count, const std::vector<double>& xyz,
                            const std::vector<std::int8_t>& status,
                            const std::vector<std::int32_t>& iterations,
                            const std::vector<double>& rmse,
                            const std::vector<double>& max_residual,
                            const std::vector<double>& condition,
                            const std::vector<std::int16_t>& n_views,
                            const std::vector<std::uint16_t>& flags) {
    std::vector<Result> results(count);
    for (std::size_t i = 0; i < count; ++i) {
        Result& result = results[i];
        result.xyz = {xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]};
        result.status = static_cast<Status>(status[i]);
        result.iterations = iterations[i];
        result.reprojection_rmse = rmse[i];
        result.max_residual = max_residual[i];
        result.condition = condition[i];
        result.n_views = n_views[i];
        result.flags = flags[i];
    }
    return results;
}

}  // namespace

std::vector<Result> triangulate_pair_batch(const Camera& left, const Camera& right,
                                           const std::vector<Vec2>& observed_left,
                                           const std::vector<Vec2>& observed_right,
                                           const std::vector<Vec3>& initial,
                                           const std::vector<Vec2>& weights,
                                           const std::vector<Vec2>& height_bounds,
                                           const Options& options) {
    const std::size_t count = initial.size();
    if (observed_left.size() != count || observed_right.size() != count ||
        (!weights.empty() && weights.size() != count) ||
        (!height_bounds.empty() && height_bounds.size() != count)) {
        throw std::invalid_argument("pair batch arrays have inconsistent lengths");
    }
    PairBatch batch;
    batch.count = count;
    batch.left = {observed_left.empty() ? nullptr : observed_left[0].data(), 2};
    batch.right = {observed_right.empty() ? nullptr : observed_right[0].data(), 2};
    batch.initial = {initial.empty() ? nullptr : initial[0].data(), 3};
    if (!weights.empty()) batch.weights = {weights[0].data(), 2};
    if (!height_bounds.empty()) batch.height_bounds = {height_bounds[0].data(), 2};

    std::vector<double> xyz(3 * count);
    std::vector<std::int8_t> status(count);
    std::vector<std::int32_t> iterations(count);
    std::vector<double> rmse(count);
    std::vector<double> max_residual(count);
    std::vector<double> condition(count);
    std::vector<std::int16_t> n_views(count);
    std::vector<std::uint16_t> flags(count);
    triangulate_pair(left, right, batch, options,
                     vector_output(xyz, status, iterations, rmse, max_residual, condition,
                                   n_views, flags));
    return collect(count, xyz, status, iterations, rmse, max_residual, condition, n_views,
                   flags);
}

Result triangulate_pair_point(const Camera& left, const Camera& right,
                              const Vec2& observed_left, const Vec2& observed_right,
                              const Vec3& initial, const Vec2& weights,
                              const Vec2* height_bounds, const Options& options) {
    Options single = options;
    single.parallel = false;
    const std::vector<Vec2> bounds =
        height_bounds != nullptr ? std::vector<Vec2>{*height_bounds} : std::vector<Vec2>{};
    const auto results = triangulate_pair_batch(
        left, right, std::vector<Vec2>{observed_left}, std::vector<Vec2>{observed_right},
        std::vector<Vec3>{initial}, std::vector<Vec2>{weights}, bounds, single);
    return results.front();
}

std::vector<Result> triangulate_multi_batch(const std::vector<Camera>& cameras,
                                            const std::vector<Vec2>& observations,
                                            const std::vector<std::uint8_t>& mask,
                                            const std::vector<Vec3>& initial,
                                            const std::vector<double>& weights,
                                            const std::vector<Vec2>& height_bounds,
                                            const Options& options) {
    const std::size_t count = initial.size();
    const std::size_t views = cameras.size();
    if (views < 2) throw std::invalid_argument("at least two cameras are required");
    if (observations.size() != count * views ||
        (!mask.empty() && mask.size() != count * views) ||
        (!weights.empty() && weights.size() != count * views) ||
        (!height_bounds.empty() && height_bounds.size() != count)) {
        throw std::invalid_argument("multi batch arrays have inconsistent lengths");
    }
    MultiBatch batch;
    batch.cameras = cameras.data();
    batch.views = views;
    batch.count = count;
    batch.observations = {observations.empty() ? nullptr : observations[0].data(),
                          static_cast<std::ptrdiff_t>(2 * views)};
    batch.mask = mask.empty() ? nullptr : mask.data();
    batch.mask_stride = static_cast<std::ptrdiff_t>(views);
    batch.initial = {initial.empty() ? nullptr : initial[0].data(), 3};
    if (!weights.empty()) {
        batch.weights = {weights.data(), static_cast<std::ptrdiff_t>(views)};
    }
    if (!height_bounds.empty()) batch.height_bounds = {height_bounds[0].data(), 2};

    std::vector<double> xyz(3 * count);
    std::vector<std::int8_t> status(count);
    std::vector<std::int32_t> iterations(count);
    std::vector<double> rmse(count);
    std::vector<double> max_residual(count);
    std::vector<double> condition(count);
    std::vector<std::int16_t> n_views(count);
    std::vector<std::uint16_t> flags(count);
    triangulate_multi(batch, options,
                      vector_output(xyz, status, iterations, rmse, max_residual, condition,
                                    n_views, flags));
    return collect(count, xyz, status, iterations, rmse, max_residual, condition, n_views,
                   flags);
}

ProjectionJacobian project_with_jacobian(const Camera& camera, const Vec3& xyz) {
    validate_camera(camera);
    PackedCamera packed;
    pack_camera(camera, packed);
    return kUseAvx ? kernel_avx::project_one(packed, xyz)
                   : kernel_baseline::project_one(packed, xyz);
}

Vec2 project(const Camera& camera, const Vec3& xyz) {
    return project_with_jacobian(camera, xyz).image;
}

}  // namespace rpctri_turbo
