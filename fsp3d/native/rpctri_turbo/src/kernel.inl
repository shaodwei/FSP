// Included once by kernel_avx.cpp and once by kernel_baseline.cpp.
// RPCTRI_TURBO_KERNEL names the namespace the instantiation lands in.

#include "internal.hpp"
#include "simd.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

namespace rpctri_turbo {
namespace RPCTRI_TURBO_KERNEL {
namespace {

using simd::V4;
using simd::add;
using simd::broadcast;
using simd::div4;
using simd::high_high;
using simd::load;
using simd::low_high;
using simd::mul;
using simd::sqrt4;
using simd::store;
using simd::sub_pairs2;
using simd::swap_pairs;
using simd::zero;

constexpr double kPi = 3.14159265358979323846;
constexpr double kEccentricitySquared = 6.6943799901413165e-3;
constexpr double kEarthRadiusM = 6378137.0;
constexpr double kDenominatorEpsilon = 1e-14;
constexpr double kInfinity = std::numeric_limits<double>::infinity();

const double kNoPoint[3] = {NAN, NAN, NAN};

// ---------------------------------------------------------------------------
// Projection and analytic Jacobian
// ---------------------------------------------------------------------------

struct ViewJacobian {
    double column;
    double row;
    // Lane k holds the derivative with respect to axis k, already divided by
    // the RPC normalisation scale and by the caller's metric factors. Lane 3 is
    // always zero so it contributes nothing to the normal equations.
    V4 jac_column;
    V4 jac_row;
    alignas(32) double column_terms[4];
    alignas(32) double row_terms[4];
};

// `metric` supplies (1/metres_per_lon, 1/metres_per_lat, 1, 0).
inline bool project_view(const PackedCamera& c, double lon, double lat, double height,
                         V4 metric, ViewJacobian& out) {
    const double x = (lon - c.lon_off) / c.lon_scale;
    const double y = (lat - c.lat_off) / c.lat_scale;
    const double z = (height - c.height_off) / c.height_scale;

    const double x2 = x * x;
    const double y2 = y * y;
    const double z2 = z * z;
    const double xy = x * y;
    const double xz = x * z;
    const double yz = y * z;

    // p[0..9] are the quadratic monomials the derivatives reuse; p[10..19] the
    // cubic ones the value polynomials need on top.
    alignas(32) double p[20];
    p[0] = 1.0;  p[1] = x;   p[2] = y;   p[3] = z;   p[4] = xy;
    p[5] = xz;   p[6] = yz;  p[7] = x2;  p[8] = y2;  p[9] = z2;
    p[10] = xy * z;  p[11] = x2 * x;  p[12] = x * y2;  p[13] = x * z2;
    p[14] = x2 * y;  p[15] = y2 * y;  p[16] = y * z2;  p[17] = x2 * z;
    p[18] = y2 * z;  p[19] = z2 * z;

    V4 value = zero();
    for (int term = 0; term < 20; ++term) {
        value = add(value, mul(load(c.value[term]), broadcast(&p[term])));
    }
    V4 dvx = zero();
    V4 dvy = zero();
    V4 dvz = zero();
    for (int term = 0; term < 10; ++term) {
        dvx = add(dvx, mul(load(c.grad_x[term]), broadcast(&p[kGradXSource[term]])));
        dvy = add(dvy, mul(load(c.grad_y[term]), broadcast(&p[kGradYSource[term]])));
        dvz = add(dvz, mul(load(c.grad_z[term]), broadcast(&p[kGradZSource[term]])));
    }

    alignas(32) double poly[4];
    store(poly, value);
    const double line_num = poly[0];
    const double line_den = poly[1];
    const double samp_num = poly[2];
    const double samp_den = poly[3];
    if (!std::isfinite(line_den) || !std::isfinite(samp_den) ||
        std::abs(line_den) <= kDenominatorEpsilon ||
        std::abs(samp_den) <= kDenominatorEpsilon) {
        return false;
    }
    out.row = c.line_off + c.line_scale * line_num / line_den;
    out.column = c.samp_off + c.samp_scale * samp_num / samp_den;

    // Multiplying a derivative by (line_den, line_num, samp_den, samp_num) and
    // subtracting the lane pairs gives both quotient-rule numerators at once.
    // Interleaving two axes per subtract, then recombining the halves, keeps
    // the whole Jacobian in registers.
    const V4 crossed = swap_pairs(value);
    const V4 xy_pair = sub_pairs2(mul(dvx, crossed), mul(dvy, crossed));
    const V4 zz_pair = sub_pairs2(mul(dvz, crossed), mul(dvz, crossed));
    const V4 line_terms = low_high(xy_pair, zz_pair);
    const V4 samp_terms = high_high(xy_pair, zz_pair);

    const double line_weight = c.line_scale / (line_den * line_den);
    const double samp_weight = c.samp_scale / (samp_den * samp_den);
    // Lane 3 of inv_scale is zero, so the unused fourth lane stays zero and
    // contributes nothing to the normal equations.
    const V4 axis_scale = mul(load(c.inv_scale), metric);
    out.jac_row = mul(broadcast(line_weight), mul(line_terms, axis_scale));
    out.jac_column = mul(broadcast(samp_weight), mul(samp_terms, axis_scale));
    store(out.row_terms, out.jac_row);
    store(out.column_terms, out.jac_column);

    return std::isfinite(out.column) && std::isfinite(out.row) &&
           std::isfinite(out.column_terms[0]) && std::isfinite(out.column_terms[1]) &&
           std::isfinite(out.column_terms[2]) && std::isfinite(out.row_terms[0]) &&
           std::isfinite(out.row_terms[1]) && std::isfinite(out.row_terms[2]);
}

// ---------------------------------------------------------------------------
// Normal equations
// ---------------------------------------------------------------------------

struct System {
    alignas(32) double a[3][4];
    alignas(32) double g[4];
    double cost;
    double residual_sum;
    double fit_residual_sum;
    double max_residual;
    bool downweighted;
};

struct Accumulator {
    V4 a0 = zero();
    V4 a1 = zero();
    V4 a2 = zero();
    V4 g = zero();

    // Matches the reference grouping: a(r,c) += (weight * j[r]) * j[c] and
    // g[r] += (weight * j[r]) * residual.
    void add_row(V4 jacobian, const double* terms, double weight, double residual) {
        const V4 weighted = mul(broadcast(weight), jacobian);
        g = add(g, mul(weighted, broadcast(residual)));
        a0 = add(a0, mul(broadcast(weight * terms[0]), jacobian));
        a1 = add(a1, mul(broadcast(weight * terms[1]), jacobian));
        a2 = add(a2, mul(broadcast(weight * terms[2]), jacobian));
    }

    void add_view(const ViewJacobian& view, double r0, double r1, double weight) {
        add_row(view.jac_column, view.column_terms, weight, r0);
        add_row(view.jac_row, view.row_terms, weight, r1);
    }

    void finish(System& system) const {
        store(system.a[0], a0);
        store(system.a[1], a1);
        store(system.a[2], a2);
        store(system.g, g);
    }
};

// ---------------------------------------------------------------------------
// Local metric scales, conditioning and the damped 3x3 solve
// ---------------------------------------------------------------------------

inline void metric_scales(double latitude, double& metres_lon, double& metres_lat) {
    const double phi = latitude * (kPi / 180.0);
    const double sin_phi = std::sin(phi);
    const double w = std::sqrt(1.0 - kEccentricitySquared * sin_phi * sin_phi);
    const double n = kEarthRadiusM / w;
    const double m = kEarthRadiusM * (1.0 - kEccentricitySquared) / (w * w * w);
    metres_lon = (kPi / 180.0) * n * std::cos(phi);
    metres_lat = (kPi / 180.0) * m;
}

inline double determinant3(double a00, double a01, double a02,
                           double a11, double a12, double a22) {
    return a00 * (a11 * a22 - a12 * a12)
         - a01 * (a01 * a22 - a12 * a02)
         + a02 * (a01 * a12 - a11 * a02);
}

// Closed-form condition number of the unit-diagonal correlation matrix derived
// from the normal matrix. b01/b02/b12 are shared with the damped solve, which
// needs exactly the same values.
inline double correlation_condition(double b01, double b02, double b12, double rcond) {
    const double p1 = b01 * b01 + b02 * b02 + b12 * b12;
    if (p1 == 0.0) {
        return 1.0;
    }
    const double q = 1.0;
    const double p2 = 2.0 * p1;
    const double p = std::sqrt(p2 / 6.0);
    const double c00 = (1.0 - q) / p;
    const double c01 = b01 / p;
    const double c02 = b02 / p;
    const double c11 = (1.0 - q) / p;
    const double c12 = b12 / p;
    const double c22 = (1.0 - q) / p;
    double r = 0.5 * determinant3(c00, c01, c02, c11, c12, c22);
    r = std::min(1.0, std::max(-1.0, r));
    const double phi = std::acos(r) / 3.0;
    const double eig_max = q + 2.0 * p * std::cos(phi);
    const double eig_min = q + 2.0 * p * std::cos(phi + 2.0 * kPi / 3.0);
    if (!std::isfinite(eig_min) || eig_min <= rcond * std::max(eig_max, 1.0)) {
        return kInfinity;
    }
    return std::sqrt(eig_max / eig_min);
}

// Quantities that stay constant across the trial steps of one iteration. The
// reference implementation recomputed all of them per trial.
struct Normalised {
    double b01 = 0.0, b02 = 0.0, b12 = 0.0;
    double rhs[3] = {0.0, 0.0, 0.0};
    double inv_diag[3] = {0.0, 0.0, 0.0};
    double gradient_norm = kInfinity;
    bool positive_diagonal = false;
};

// Every square root and division below is done four lanes at a time. Both are
// correctly rounded per lane, so the packed forms produce bit-identical results
// to the scalar ones while issuing a third of the operations.
inline void normalise(const System& system, Normalised& out) {
    const double a00 = system.a[0][0];
    const double a11 = system.a[1][1];
    const double a22 = system.a[2][2];
    out.positive_diagonal = a00 > 0.0 && a11 > 0.0 && a22 > 0.0;
    if (!out.positive_diagonal) {
        return;
    }
    alignas(32) double diagonal[4] = {a00, a11, a22, 1.0};
    alignas(32) double root[4];
    store(root, sqrt4(load(diagonal)));
    const double d0 = root[0];
    const double d1 = root[1];
    const double d2 = root[2];

    alignas(32) const double upper[4] = {system.a[0][1], system.a[0][2], system.a[1][2],
                                         0.0};
    alignas(32) const double pairs[4] = {d0 * d1, d0 * d2, d1 * d2, 1.0};
    alignas(32) double correlation[4];
    store(correlation, div4(load(upper), load(pairs)));
    out.b01 = correlation[0];
    out.b02 = correlation[1];
    out.b12 = correlation[2];

    alignas(32) double scaled[4];
    store(scaled, div4(load(system.g), load(root)));
    out.rhs[0] = -scaled[0];
    out.rhs[1] = -scaled[1];
    out.rhs[2] = -scaled[2];
    out.gradient_norm =
        std::sqrt(scaled[0] * scaled[0] + scaled[1] * scaled[1] + scaled[2] * scaled[2]);

    alignas(32) const double one[4] = {1.0, 1.0, 1.0, 1.0};
    alignas(32) double reciprocal[4];
    store(reciprocal, div4(load(one), load(root)));
    out.inv_diag[0] = reciprocal[0];
    out.inv_diag[1] = reciprocal[1];
    out.inv_diag[2] = reciprocal[2];
}

// Square-root-free Cholesky (LDL^T) of the damped correlation matrix followed
// by the two triangular solves. It is the same factorisation as LL^T with
// L_ll = L_ldl * sqrt(D), so the positive-definiteness pivots carry over as
// d_i > rcond^2, but it drops three square roots from a chain in which every
// operation depends on the previous one.
inline bool solve_damped(const Normalised& n, double damping, double rcond, double* step) {
    const double pivot_floor = rcond * rcond;
    const double d0 = 1.0 + damping;
    if (!(d0 > pivot_floor)) return false;
    const double q0 = 1.0 / d0;
    const double l10 = n.b01 * q0;
    const double l20 = n.b02 * q0;
    const double d1 = d0 - n.b01 * l10;
    if (!(d1 > pivot_floor)) return false;
    const double q1 = 1.0 / d1;
    const double l21 = (n.b12 - n.b02 * l10) * q1;
    const double d2 = d0 - n.b02 * l20 - l21 * l21 * d1;
    if (!(d2 > pivot_floor)) return false;
    const double q2 = 1.0 / d2;

    const double y0 = n.rhs[0];
    const double y1 = n.rhs[1] - l10 * y0;
    const double y2 = n.rhs[2] - l20 * y0 - l21 * y1;
    const double s2 = y2 * q2;
    const double s1 = y1 * q1 - l21 * s2;
    const double s0 = y0 * q0 - l10 * s1 - l20 * s2;

    step[0] = s0 * n.inv_diag[0];
    step[1] = s1 * n.inv_diag[1];
    step[2] = s2 * n.inv_diag[2];
    return std::isfinite(step[0]) && std::isfinite(step[1]) && std::isfinite(step[2]);
}

inline double limit_step(double* step, double max_horizontal, double max_vertical) {
    const double horizontal = std::hypot(step[0], step[1]);
    if (horizontal > max_horizontal) {
        const double scale = max_horizontal / horizontal;
        step[0] *= scale;
        step[1] *= scale;
    }
    if (std::abs(step[2]) > max_vertical) {
        step[2] = std::copysign(max_vertical, step[2]);
    }
    return std::sqrt(step[0] * step[0] + step[1] * step[1] + step[2] * step[2]);
}

inline bool outside_domain(const PackedCamera& c, const double* xyz) {
    return xyz[0] < c.domain[0] || xyz[0] > c.domain[1] ||
           xyz[1] < c.domain[2] || xyz[1] > c.domain[3] ||
           xyz[2] < c.domain[4] || xyz[2] > c.domain[5];
}

inline bool finite2(const double* v) {
    return std::isfinite(v[0]) && std::isfinite(v[1]);
}

inline bool finite3(const double* v) {
    return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
}

inline bool at_bound(const double* bounds, double height) {
    return bounds != nullptr && (std::abs(height - bounds[0]) <= 1e-8 ||
                                 std::abs(height - bounds[1]) <= 1e-8);
}

inline void emit(const Output& out, std::size_t index, const double* xyz, Status status,
                 int iterations, double rmse, double max_residual, double condition,
                 int n_views, std::uint16_t flags) {
    if (out.xyz != nullptr) {
        double* target = out.xyz + 3 * index;
        target[0] = xyz[0];
        target[1] = xyz[1];
        target[2] = xyz[2];
    }
    if (out.status != nullptr) out.status[index] = static_cast<std::int8_t>(status);
    if (out.iterations != nullptr) out.iterations[index] = iterations;
    if (out.reprojection_rmse != nullptr) out.reprojection_rmse[index] = rmse;
    if (out.max_residual != nullptr) out.max_residual[index] = max_residual;
    if (out.condition != nullptr) out.condition[index] = condition;
    if (out.n_views != nullptr) out.n_views[index] = static_cast<std::int16_t>(n_views);
    if (out.flags != nullptr) out.flags[index] = flags;
}

// ---------------------------------------------------------------------------
// Two-view solver
// ---------------------------------------------------------------------------

inline bool pair_system(const PackedCamera& left, const PackedCamera& right,
                        const double* observed_left, const double* observed_right,
                        const double* weights, const double* xyz, V4 metric,
                        System& system) {
    system.cost = 0.0;
    system.residual_sum = 0.0;
    system.max_residual = 0.0;
    Accumulator accumulator;
    const PackedCamera* cameras[2] = {&left, &right};
    const double* observations[2] = {observed_left, observed_right};
    for (int view = 0; view < 2; ++view) {
        ViewJacobian projection;
        if (!project_view(*cameras[view], xyz[0], xyz[1], xyz[2], metric, projection)) {
            return false;
        }
        const double r0 = projection.column - observations[view][0];
        const double r1 = projection.row - observations[view][1];
        system.residual_sum += r0 * r0 + r1 * r1;
        system.max_residual =
            std::max(system.max_residual, std::max(std::abs(r0), std::abs(r1)));
        system.cost += 0.5 * weights[view] * (r0 * r0 + r1 * r1);
        accumulator.add_view(projection, r0, r1, weights[view]);
    }
    accumulator.finish(system);
    return true;
}

void solve_pair_point(const PackedCamera& left, const PackedCamera& right,
                      const double* observed_left, const double* observed_right,
                      const double* initial, const double* weights,
                      const double* bounds, const Options& options,
                      const Output& out, std::size_t index) {
    const double unit_weights[2] = {1.0, 1.0};
    const double* w = weights != nullptr ? weights : unit_weights;
    if (!finite2(observed_left) || !finite2(observed_right) || !finite3(initial) ||
        !finite2(w) || w[0] <= 0.0 || w[1] <= 0.0 ||
        (bounds != nullptr && (!finite2(bounds) || bounds[0] > bounds[1]))) {
        emit(out, index, kNoPoint, Status::InvalidInput, 0, NAN, NAN, kInfinity, 2, 0);
        return;
    }
    double xyz[3] = {initial[0], initial[1], initial[2]};
    if (bounds != nullptr) {
        xyz[2] = std::min(bounds[1], std::max(bounds[0], xyz[2]));
    }
    double metres_lon = 0.0;
    double metres_lat = 0.0;
    metric_scales(xyz[1], metres_lon, metres_lat);
    if (!(metres_lon > 0.0) || !std::isfinite(metres_lon + metres_lat)) {
        emit(out, index, kNoPoint, Status::InvalidInput, 0, NAN, NAN, kInfinity, 2, 0);
        return;
    }
    alignas(32) const double metric_values[4] = {1.0 / metres_lon, 1.0 / metres_lat, 1.0,
                                                 0.0};
    const V4 metric = load(metric_values);

    std::uint16_t flags = 0;
    double damping = options.initial_damping;
    double last_condition = kInfinity;
    double last_rmse = NAN;
    double last_max = NAN;
    int accepted = 0;

    System systems[2];
    System* current = &systems[0];
    System* trial = &systems[1];
    if (!pair_system(left, right, observed_left, observed_right, w, xyz, metric,
                     *current)) {
        emit(out, index, kNoPoint, Status::Nonfinite, 0, NAN, NAN, kInfinity, 2, flags);
        return;
    }

    for (int iteration = 0; iteration < options.max_iter; ++iteration) {
        if (!std::isfinite(current->cost)) {
            emit(out, index, kNoPoint, Status::Nonfinite, accepted, NAN, NAN,
                 last_condition, 2, flags);
            return;
        }
        const double rmse = std::sqrt(current->residual_sum / 4.0);
        Normalised normalised;
        normalise(*current, normalised);
        const double condition =
            normalised.positive_diagonal
                ? correlation_condition(normalised.b01, normalised.b02, normalised.b12,
                                        options.singularity_rcond)
                : kInfinity;
        last_condition = condition;
        last_rmse = rmse;
        last_max = current->max_residual;
        if (!std::isfinite(condition) || condition > options.max_condition) {
            emit(out, index, kNoPoint, Status::IllConditioned, accepted, rmse,
                 current->max_residual, condition, 2, flags);
            return;
        }
        if (condition > options.weak_condition) {
            flags |= WeakGeometry;
        }
        if (rmse <= options.reproj_tol_px && normalised.gradient_norm <= 1e-9) {
            if (outside_domain(left, xyz) || outside_domain(right, xyz)) {
                flags |= RpcDomainExtrapolation;
            }
            if (at_bound(bounds, xyz[2])) {
                flags |= HeightAtBound;
            }
            emit(out, index, xyz, Status::Converged, accepted, rmse,
                 current->max_residual, condition, 2, flags);
            return;
        }

        bool took_step = false;
        double step_norm = kInfinity;
        double relative_reduction = 0.0;
        for (int attempt = 0; attempt < options.max_trial_steps; ++attempt) {
            double step[3];
            if (!solve_damped(normalised, damping, options.singularity_rcond, step)) {
                damping *= options.damping_up;
                continue;
            }
            step_norm = limit_step(step, options.max_horizontal_step_m,
                                   options.max_vertical_step_m);
            double candidate[3] = {xyz[0] + step[0] / metres_lon,
                                   xyz[1] + step[1] / metres_lat, xyz[2] + step[2]};
            if (bounds != nullptr) {
                candidate[2] = std::min(bounds[1], std::max(bounds[0], candidate[2]));
                const double dz = candidate[2] - xyz[2];
                step_norm = std::sqrt(step[0] * step[0] + step[1] * step[1] + dz * dz);
            }
            const bool ok = pair_system(left, right, observed_left, observed_right, w,
                                        candidate, metric, *trial);
            const double tolerance = 1e-15 * std::max(1.0, current->cost);
            if (ok && trial->cost <= current->cost + tolerance) {
                relative_reduction = std::max(0.0, current->cost - trial->cost) /
                                     std::max(current->cost, 1e-30);
                xyz[0] = candidate[0];
                xyz[1] = candidate[1];
                xyz[2] = candidate[2];
                ++accepted;
                damping = std::max(1e-15, damping * options.damping_down);
                last_rmse = std::sqrt(trial->residual_sum / 4.0);
                last_max = trial->max_residual;
                // The accepted trial was evaluated at exactly the new xyz, so
                // the next iteration reuses it rather than rebuilding it.
                std::swap(current, trial);
#ifdef RPCTRI_TURBO_NO_SYSTEM_REUSE
                pair_system(left, right, observed_left, observed_right, w, xyz, metric,
                            *current);  // attribution build only
#endif
                took_step = true;
                break;
            }
            damping *= options.damping_up;
        }
        if (!took_step) {
            emit(out, index, kNoPoint, Status::NoDescent, accepted, rmse,
                 current->max_residual, condition, 2, flags);
            return;
        }
        if (accepted >= options.min_iter && step_norm <= options.step_tol_m &&
            last_rmse <= options.reproj_tol_px &&
            (relative_reduction <= options.relative_cost_tol ||
             step_norm <= options.step_tol_m)) {
            if (outside_domain(left, xyz) || outside_domain(right, xyz)) {
                flags |= RpcDomainExtrapolation;
            }
            if (at_bound(bounds, xyz[2])) {
                flags |= HeightAtBound;
            }
            emit(out, index, xyz, Status::Converged, accepted, last_rmse, last_max,
                 last_condition, 2, flags);
            return;
        }
    }
    emit(out, index, kNoPoint, Status::MaxIter, accepted, last_rmse, last_max,
         last_condition, 2, flags);
}

// ---------------------------------------------------------------------------
// Multi-view solver
// ---------------------------------------------------------------------------

// `active` lists the view indices that take part, so the inner loop carries no
// mask test at all.
inline bool multi_system(const PackedCamera* cameras, const std::uint32_t* active,
                         int active_count, const double* observations,
                         const double* weights, const double* xyz, V4 metric,
                         const Options& options, System& system) {
    system.cost = 0.0;
    system.residual_sum = 0.0;
    system.fit_residual_sum = 0.0;
    system.max_residual = 0.0;
    system.downweighted = false;
    Accumulator accumulator;
    for (int slot = 0; slot < active_count; ++slot) {
        const std::size_t view = active[slot];
        ViewJacobian projection;
        if (!project_view(cameras[view], xyz[0], xyz[1], xyz[2], metric, projection)) {
            return false;
        }
        const double observed_column = observations[2 * view];
        const double observed_row = observations[2 * view + 1];
        const double r0 = projection.column - observed_column;
        const double r1 = projection.row - observed_row;
        const double squared = r0 * r0 + r1 * r1;
        const double norm = std::sqrt(squared);
        const double weight = weights != nullptr ? weights[view] : 1.0;
        system.residual_sum += squared;
        system.max_residual =
            std::max(system.max_residual, std::max(std::abs(r0), std::abs(r1)));
        double robust = 1.0;
        if (options.huber && norm > options.huber_delta_px) {
            robust = options.huber_delta_px / norm;
            system.downweighted = true;
            system.cost +=
                weight * options.huber_delta_px * (norm - 0.5 * options.huber_delta_px);
            system.fit_residual_sum += options.huber_delta_px * options.huber_delta_px;
        } else {
            system.cost += 0.5 * weight * squared;
            system.fit_residual_sum += squared;
        }
        accumulator.add_view(projection, r0, r1, weight * robust);
    }
    accumulator.finish(system);
    return true;
}

inline std::uint16_t multi_domain_flag(const PackedCamera* cameras,
                                       const std::uint32_t* active, int active_count,
                                       const double* xyz) {
    for (int slot = 0; slot < active_count; ++slot) {
        if (outside_domain(cameras[active[slot]], xyz)) return RpcDomainExtrapolation;
    }
    return 0;
}

void solve_multi_point(const PackedCamera* cameras, std::size_t views,
                       const double* observations, const std::uint8_t* mask,
                       const double* initial, const double* weights,
                       const double* bounds, const Options& options, const Output& out,
                       std::size_t index, std::uint32_t* active) {
    // A null mask means "use every view whose observation is finite", matching
    // the reference default; an explicit mask selects views and then requires
    // their observations to be valid.
    int n_views = 0;
    for (std::size_t view = 0; view < views; ++view) {
        const double* observed = observations + 2 * view;
        if (mask != nullptr) {
            if (mask[view] == 0) continue;
        } else if (!finite2(observed)) {
            continue;
        }
        active[n_views] = static_cast<std::uint32_t>(view);
        ++n_views;
        const double weight = weights != nullptr ? weights[view] : 1.0;
        if (!finite2(observed) || !std::isfinite(weight) || weight <= 0.0) {
            emit(out, index, kNoPoint, Status::InvalidInput, 0, NAN, NAN, kInfinity,
                 n_views, 0);
            return;
        }
    }
    if (n_views < options.min_views) {
        emit(out, index, kNoPoint, Status::InsufficientViews, 0, NAN, NAN, kInfinity,
             n_views, 0);
        return;
    }
    if (!finite3(initial) ||
        (bounds != nullptr && (!finite2(bounds) || bounds[0] > bounds[1]))) {
        emit(out, index, kNoPoint, Status::InvalidInput, 0, NAN, NAN, kInfinity, n_views,
             0);
        return;
    }
    double xyz[3] = {initial[0], initial[1], initial[2]};
    if (bounds != nullptr) {
        xyz[2] = std::min(bounds[1], std::max(bounds[0], xyz[2]));
    }
    double metres_lon = 0.0;
    double metres_lat = 0.0;
    metric_scales(xyz[1], metres_lon, metres_lat);
    if (!(metres_lon > 0.0) || !std::isfinite(metres_lon + metres_lat)) {
        emit(out, index, kNoPoint, Status::InvalidInput, 0, NAN, NAN, kInfinity, n_views,
             0);
        return;
    }
    alignas(32) const double metric_values[4] = {1.0 / metres_lon, 1.0 / metres_lat, 1.0,
                                                 0.0};
    const V4 metric = load(metric_values);
    const double observation_count = 2.0 * static_cast<double>(n_views);

    std::uint16_t flags = 0;
    double damping = options.initial_damping;
    double last_condition = kInfinity;
    double last_rmse = NAN;
    double last_max = NAN;
    double last_fit_rmse = NAN;
    int accepted = 0;

    System systems[2];
    System* current = &systems[0];
    System* trial = &systems[1];
    if (!multi_system(cameras, active, n_views, observations, weights, xyz, metric,
                      options, *current)) {
        emit(out, index, kNoPoint, Status::Nonfinite, 0, NAN, NAN, kInfinity, n_views,
             flags);
        return;
    }

    for (int iteration = 0; iteration < options.max_iter; ++iteration) {
        if (!std::isfinite(current->cost)) {
            emit(out, index, kNoPoint, Status::Nonfinite, accepted, NAN, NAN,
                 last_condition, n_views, flags);
            return;
        }
        const double rmse = std::sqrt(current->residual_sum / observation_count);
        const double fit_rmse = std::sqrt(current->fit_residual_sum / observation_count);
        Normalised normalised;
        normalise(*current, normalised);
        const double condition =
            normalised.positive_diagonal
                ? correlation_condition(normalised.b01, normalised.b02, normalised.b12,
                                        options.singularity_rcond)
                : kInfinity;
        last_condition = condition;
        last_rmse = rmse;
        last_fit_rmse = fit_rmse;
        last_max = current->max_residual;
        if (!std::isfinite(condition) || condition > options.max_condition) {
            emit(out, index, kNoPoint, Status::IllConditioned, accepted, rmse,
                 current->max_residual, condition, n_views, flags);
            return;
        }
        if (condition > options.weak_condition) {
            flags |= WeakGeometry;
        }
        if (current->downweighted) {
            flags |= RobustDownweighted;
        }
        if (fit_rmse <= options.reproj_tol_px && normalised.gradient_norm <= 1e-9) {
            flags |= multi_domain_flag(cameras, active, n_views, xyz);
            if (at_bound(bounds, xyz[2])) {
                flags |= HeightAtBound;
            }
            emit(out, index, xyz, Status::Converged, accepted, rmse,
                 current->max_residual, condition, n_views, flags);
            return;
        }

        bool took_step = false;
        double step_norm = kInfinity;
        double relative_reduction = 0.0;
        for (int attempt = 0; attempt < options.max_trial_steps; ++attempt) {
            double step[3];
            if (!solve_damped(normalised, damping, options.singularity_rcond, step)) {
                damping *= options.damping_up;
                continue;
            }
            step_norm = limit_step(step, options.max_horizontal_step_m,
                                   options.max_vertical_step_m);
            double candidate[3] = {xyz[0] + step[0] / metres_lon,
                                   xyz[1] + step[1] / metres_lat, xyz[2] + step[2]};
            if (bounds != nullptr) {
                candidate[2] = std::min(bounds[1], std::max(bounds[0], candidate[2]));
                const double dz = candidate[2] - xyz[2];
                step_norm = std::sqrt(step[0] * step[0] + step[1] * step[1] + dz * dz);
            }
            const bool ok = multi_system(cameras, active, n_views, observations, weights,
                                         candidate, metric, options, *trial);
            const double tolerance = 1e-15 * std::max(1.0, current->cost);
            if (ok && trial->cost <= current->cost + tolerance) {
                relative_reduction = std::max(0.0, current->cost - trial->cost) /
                                     std::max(current->cost, 1e-30);
                xyz[0] = candidate[0];
                xyz[1] = candidate[1];
                xyz[2] = candidate[2];
                ++accepted;
                damping = std::max(1e-15, damping * options.damping_down);
                last_rmse = std::sqrt(trial->residual_sum / observation_count);
                last_fit_rmse = std::sqrt(trial->fit_residual_sum / observation_count);
                last_max = trial->max_residual;
                if (trial->downweighted) {
                    flags |= RobustDownweighted;
                }
                std::swap(current, trial);
#ifdef RPCTRI_TURBO_NO_SYSTEM_REUSE
                multi_system(cameras, active, n_views, observations, weights, xyz, metric,
                             options, *current);  // attribution build only
#endif
                took_step = true;
                break;
            }
            damping *= options.damping_up;
        }
        if (!took_step) {
            emit(out, index, kNoPoint, Status::NoDescent, accepted, rmse,
                 current->max_residual, condition, n_views, flags);
            return;
        }
        if (accepted >= options.min_iter && step_norm <= options.step_tol_m &&
            last_fit_rmse <= options.reproj_tol_px &&
            (relative_reduction <= options.relative_cost_tol ||
             step_norm <= options.step_tol_m)) {
            flags |= multi_domain_flag(cameras, active, n_views, xyz);
            if (at_bound(bounds, xyz[2])) {
                flags |= HeightAtBound;
            }
            emit(out, index, xyz, Status::Converged, accepted, last_rmse, last_max,
                 last_condition, n_views, flags);
            return;
        }
    }
    emit(out, index, kNoPoint, Status::MaxIter, accepted, last_rmse, last_max,
         last_condition, n_views, flags);
}

}  // namespace

void solve_pair_range(const PairJob& job, std::size_t begin, std::size_t end) {
    const PairBatch& batch = *job.batch;
    const bool has_weights = batch.weights.data != nullptr;
    const bool has_bounds = batch.height_bounds.data != nullptr;
    for (std::size_t i = begin; i < end; ++i) {
        solve_pair_point(*job.left, *job.right, batch.left.at(i), batch.right.at(i),
                         batch.initial.at(i), has_weights ? batch.weights.at(i) : nullptr,
                         has_bounds ? batch.height_bounds.at(i) : nullptr, *job.options,
                         *job.output, i);
    }
}

void solve_multi_range(const MultiJob& job, std::size_t begin, std::size_t end) {
    const MultiBatch& batch = *job.batch;
    const bool has_weights = batch.weights.data != nullptr;
    const bool has_bounds = batch.height_bounds.data != nullptr;
    // One scratch buffer per chunk, reused by every point in it.
    std::vector<std::uint32_t> active(job.views);
    for (std::size_t i = begin; i < end; ++i) {
        const std::uint8_t* mask =
            batch.mask != nullptr
                ? batch.mask + static_cast<std::ptrdiff_t>(i) * batch.mask_stride
                : nullptr;
        solve_multi_point(job.cameras, job.views, batch.observations.at(i), mask,
                          batch.initial.at(i),
                          has_weights ? batch.weights.at(i) : nullptr,
                          has_bounds ? batch.height_bounds.at(i) : nullptr, *job.options,
                          *job.output, i, active.data());
    }
}

ProjectionJacobian project_one(const PackedCamera& camera, const Vec3& xyz) {
    ProjectionJacobian result;
    alignas(32) const double unit[4] = {1.0, 1.0, 1.0, 0.0};
    ViewJacobian view;
    if (!project_view(camera, xyz[0], xyz[1], xyz[2], load(unit), view)) {
        return result;
    }
    result.image = {view.column, view.row};
    for (std::size_t axis = 0; axis < 3; ++axis) {
        result.jacobian[0][axis] = view.column_terms[axis];
        result.jacobian[1][axis] = view.row_terms[axis];
    }
    result.finite = true;
    return result;
}

}  // namespace RPCTRI_TURBO_KERNEL
}  // namespace rpctri_turbo
