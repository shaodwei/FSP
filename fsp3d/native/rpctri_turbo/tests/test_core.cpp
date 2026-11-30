#include "rpctri_turbo/triangulation.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

using namespace rpctri_turbo;

namespace {

int failures = 0;

void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

Camera camera(std::size_t index) {
    Camera result;
    auto& c = result.coefficients;
    c[0] = c[1] = 400.0;
    c[2] = 38.89;
    c[3] = -76.56;
    c[4] = 30.0;
    c[5] = c[6] = 400.0;
    c[7] = c[8] = 0.002;
    c[9] = 50.0;
    c[12] = 1.0;
    c[13] = 0.03 * (static_cast<double>(index) - 2.0);
    c[30] = 1.0;
    c[51] = 1.0;
    c[53] = -0.35 + 0.175 * static_cast<double>(index);
    c[70] = 1.0;
    result.valid_domain = {-76.562, -76.558, 38.888, 38.892, -20.0, 80.0};
    return result;
}

// A dense cubic camera exercises every basis term and every derivative term,
// which the linear scene above never touches.
Camera dense_camera(unsigned seed) {
    Camera result = camera(2);
    unsigned state = seed;
    auto next = [&state]() {
        state = state * 1664525u + 1013904223u;
        return (static_cast<double>(state >> 8) / 16777216.0 - 0.5) * 0.02;
    };
    for (int block : {10, 50}) {
        for (int term = 0; term < 20; ++term) {
            result.coefficients[static_cast<std::size_t>(block + term)] += next();
        }
    }
    for (int block : {30, 70}) {
        result.coefficients[static_cast<std::size_t>(block)] = 1.0;
        for (int term = 1; term < 20; ++term) {
            result.coefficients[static_cast<std::size_t>(block + term)] = next();
        }
    }
    return result;
}

}  // namespace

int main() {
    std::cout << "kernel=" << active_kernel() << " hardware_threads=" << max_threads()
              << '\n';

    const Camera left = camera(0);
    const Camera right = camera(4);
    const Vec3 truth{-76.5593, 38.8908, 42.0};
    const Vec2 observed_left = project(left, truth);
    const Vec2 observed_right = project(right, truth);

    // Analytic Jacobian against central differences, on both the linear and the
    // dense cubic camera.
    for (const Camera& subject : {left, dense_camera(7u)}) {
        const ProjectionJacobian analytic = project_with_jacobian(subject, truth);
        require(analytic.finite, "analytic projection must be finite");
        for (std::size_t axis = 0; axis < 3; ++axis) {
            Vec3 plus = truth;
            Vec3 minus = truth;
            const double step = axis == 2 ? 1e-3 : 1e-8;
            plus[axis] += step;
            minus[axis] -= step;
            const Vec2 difference{
                (project(subject, plus)[0] - project(subject, minus)[0]) / (2.0 * step),
                (project(subject, plus)[1] - project(subject, minus)[1]) / (2.0 * step),
            };
            for (std::size_t component = 0; component < 2; ++component) {
                const double error =
                    std::abs(analytic.jacobian[component][axis] - difference[component]);
                require(error < 2e-4 || error < 2e-6 * std::abs(difference[component]),
                        "analytic Jacobian disagrees with finite difference");
            }
        }
    }

    Options options;
    options.reproj_tol_px = 1e-6;
    options.parallel = false;
    const Vec3 initial{truth[0], truth[1], truth[2] + 20.0};
    const Result point = triangulate_pair_point(left, right, observed_left, observed_right,
                                                initial, Vec2{1.0, 1.0}, nullptr, options);
    require(point.status == Status::Converged, "pair point must converge");
    require(std::abs(point.xyz[0] - truth[0]) < 1e-9 &&
                std::abs(point.xyz[1] - truth[1]) < 1e-9 &&
                std::abs(point.xyz[2] - truth[2]) < 1e-6,
            "pair point accuracy");

    constexpr std::size_t count = 4096;
    std::vector<Vec2> left_obs(count), right_obs(count);
    std::vector<Vec3> initials(count, initial);
    std::vector<Vec3> truths(count);
    for (std::size_t i = 0; i < count; ++i) {
        const Vec3 xyz{truth[0] + 1e-4 * static_cast<double>(i % 17),
                       truth[1] + 1e-4 * static_cast<double>(i % 13),
                       truth[2] + static_cast<double>(i % 9)};
        truths[i] = xyz;
        left_obs[i] = project(left, xyz);
        right_obs[i] = project(right, xyz);
        initials[i] = {xyz[0], xyz[1], xyz[2] + 20.0};
    }
    const auto serial =
        triangulate_pair_batch(left, right, left_obs, right_obs, initials, {}, {}, options);
    for (const unsigned threads : {2u, 4u}) {
        Options parallel_options = options;
        parallel_options.parallel = true;
        parallel_options.thread_count = threads;
        const auto parallel = triangulate_pair_batch(left, right, left_obs, right_obs,
                                                     initials, {}, {}, parallel_options);
        require(serial.size() == count && parallel.size() == count, "pair batch size");
        for (std::size_t i = 0; i < count; ++i) {
            require(serial[i].status == Status::Converged &&
                        parallel[i].status == Status::Converged,
                    "pair batch convergence");
            require(serial[i].xyz[0] == parallel[i].xyz[0] &&
                        serial[i].xyz[1] == parallel[i].xyz[1] &&
                        serial[i].xyz[2] == parallel[i].xyz[2] &&
                        serial[i].iterations == parallel[i].iterations &&
                        serial[i].condition == parallel[i].condition,
                    "serial and parallel must be bit-identical");
            require(std::abs(serial[i].xyz[2] - truths[i][2]) < 1e-6, "pair batch accuracy");
        }
    }

    // Wide bounds must not disturb the unbounded answer.
    {
        const std::vector<Vec2> wide(count, Vec2{-100.0, 100.0});
        const auto bounded = triangulate_pair_batch(left, right, left_obs, right_obs,
                                                    initials, {}, wide, options);
        for (std::size_t i = 0; i < count; ++i) {
            require(bounded[i].status == Status::Converged, "wide bounds convergence");
            require(std::abs(bounded[i].xyz[2] - truths[i][2]) < 1e-6,
                    "wide bounds accuracy");
            require((bounded[i].flags & HeightAtBound) == 0,
                    "wide bounds must not report HeightAtBound");
        }
    }

    // A height pinned to the truth must clamp every step and report the flag.
    {
        std::vector<Vec2> pinned(count);
        for (std::size_t i = 0; i < count; ++i) {
            pinned[i] = {truths[i][2], truths[i][2]};
        }
        const auto clamped = triangulate_pair_batch(left, right, left_obs, right_obs,
                                                    initials, {}, pinned, options);
        for (std::size_t i = 0; i < count; ++i) {
            require(clamped[i].status == Status::Converged, "pinned height convergence");
            require(clamped[i].xyz[2] == truths[i][2], "pinned height must not move");
            require((clamped[i].flags & HeightAtBound) != 0,
                    "pinned height must raise HeightAtBound");
        }
    }

    std::vector<Camera> cameras;
    for (std::size_t i = 0; i < 5; ++i) cameras.push_back(camera(i));
    std::vector<Vec2> observations(count * cameras.size());
    std::vector<std::uint8_t> mask(count * cameras.size(), 1);
    for (std::size_t i = 0; i < count; ++i) {
        for (std::size_t view = 0; view < cameras.size(); ++view) {
            observations[i * cameras.size() + view] = project(cameras[view], truths[i]);
        }
    }
    Options multi_options = options;
    multi_options.huber = false;
    const auto multi = triangulate_multi_batch(cameras, observations, mask, initials, {},
                                               {}, multi_options);
    require(multi.size() == count, "multi batch size");
    for (std::size_t i = 0; i < count; ++i) {
        require(multi[i].status == Status::Converged, "multi convergence");
        require(multi[i].n_views == 5, "multi view count");
        require(std::abs(multi[i].xyz[2] - truths[i][2]) < 1e-6, "multi accuracy");
    }

    // Explicit weights of 1.0 must reproduce the unweighted answer exactly.
    {
        const std::vector<double> unit(count * cameras.size(), 1.0);
        const auto weighted = triangulate_multi_batch(cameras, observations, mask, initials,
                                                      unit, {}, multi_options);
        for (std::size_t i = 0; i < count; ++i) {
            require(weighted[i].xyz[2] == multi[i].xyz[2] &&
                        weighted[i].condition == multi[i].condition,
                    "unit weights must be a no-op");
        }
    }

    // Huber must down-weight a gross outlier and flag it.
    {
        std::vector<Vec2> outliers = observations;
        outliers[2][0] += 25.0;
        Options robust = options;
        robust.huber = true;
        robust.reproj_tol_px = 1.0;
        const auto result = triangulate_multi_batch(cameras, outliers, mask, initials, {},
                                                    {}, robust);
        require((result[0].flags & RobustDownweighted) != 0,
                "huber must flag a down-weighted observation");
        require(std::abs(result[0].xyz[2] - truths[0][2]) < 1.0,
                "huber must keep the outlier from dominating");
    }

    // A masked-out view and a NaN observation must both reduce the view count.
    {
        std::vector<std::uint8_t> partial = mask;
        partial[0] = 0;
        partial[1] = 0;
        partial[2] = 0;
        partial[3] = 0;
        const auto invalid = triangulate_multi_batch(cameras, observations, partial,
                                                     initials, {}, {}, multi_options);
        require(invalid[0].status == Status::InsufficientViews,
                "mask must report insufficient views");
        require(invalid[0].n_views == 1, "masked view count");

        std::vector<Vec2> holes = observations;
        holes[1] = {NAN, NAN};
        std::vector<std::uint8_t> empty_mask;
        const auto derived = triangulate_multi_batch(cameras, holes, empty_mask, initials,
                                                     {}, {}, multi_options);
        require(derived[0].status == Status::Converged, "non-finite views must be skipped");
        require(derived[0].n_views == 4, "derived view count");
    }

    if (failures != 0) {
        std::cerr << "rpctri_turbo_tests: " << failures << " FAILURE(S)\n";
        return 1;
    }
    std::cout << "rpctri_turbo_tests: PASS\n";
    return 0;
}
