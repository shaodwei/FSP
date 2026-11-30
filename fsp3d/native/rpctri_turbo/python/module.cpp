#include "rpctri_turbo/triangulation.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;
using namespace rpctri_turbo;

namespace {

// Inputs are read straight out of the NumPy buffer. The only requirement is
// that the trailing axes of a point are contiguous; the point axis may have any
// stride, so a view like observations[:, 0] needs no copy. Anything else is
// materialised once by NumPy itself.
struct InputView {
    py::object owner;
    const double* data = nullptr;
    std::ptrdiff_t stride = 0;
    py::ssize_t count = 0;
};

bool trailing_contiguous(const py::buffer_info& info) {
    py::ssize_t expected = static_cast<py::ssize_t>(sizeof(double));
    for (py::ssize_t axis = info.ndim - 1; axis >= 1; --axis) {
        if (info.strides[axis] != expected) return false;
        expected *= info.shape[axis];
    }
    return true;
}

InputView take_double(const py::object& value, const std::vector<py::ssize_t>& tail,
                      const char* name) {
    py::array_t<double, py::array::forcecast> array(value);
    py::buffer_info info = array.request();
    if (info.ndim != static_cast<py::ssize_t>(tail.size()) + 1) {
        throw std::invalid_argument(std::string(name) + " has the wrong number of dimensions");
    }
    for (std::size_t axis = 0; axis < tail.size(); ++axis) {
        if (tail[axis] >= 0 && info.shape[axis + 1] != tail[axis]) {
            throw std::invalid_argument(std::string(name) + " has the wrong shape");
        }
    }
    InputView view;
    if (!trailing_contiguous(info)) {
        py::array_t<double, py::array::c_style | py::array::forcecast> packed(array);
        info = packed.request();
        view.owner = std::move(packed);
    } else {
        view.owner = std::move(array);
    }
    view.data = static_cast<const double*>(info.ptr);
    view.count = info.shape[0];
    view.stride = info.shape[0] > 1
                      ? info.strides[0] / static_cast<py::ssize_t>(sizeof(double))
                      : 0;
    return view;
}

Camera camera_from_arrays(const py::object& coefficients, const py::object& domain,
                          const char* name) {
    py::array_t<double, py::array::c_style | py::array::forcecast> c(coefficients);
    py::array_t<double, py::array::c_style | py::array::forcecast> d(domain);
    if (c.size() != 90 || d.size() != 6) {
        throw std::invalid_argument(std::string(name) +
                                    " must supply 90 coefficients and 6 domain values");
    }
    Camera camera;
    std::copy(c.data(), c.data() + 90, camera.coefficients.begin());
    std::copy(d.data(), d.data() + 6, camera.valid_domain.begin());
    return camera;
}

Options options_from_dict(const py::dict& values) {
    Options options;
    auto number = [&](const char* key, double& target) {
        if (values.contains(key)) target = py::cast<double>(values[key]);
    };
    auto integer = [&](const char* key, int& target) {
        if (values.contains(key)) target = py::cast<int>(values[key]);
    };
    integer("max_iter", options.max_iter);
    integer("min_iter", options.min_iter);
    number("reproj_tol_px", options.reproj_tol_px);
    number("step_tol_m", options.step_tol_m);
    number("relative_cost_tol", options.relative_cost_tol);
    number("initial_damping", options.initial_damping);
    number("damping_up", options.damping_up);
    number("damping_down", options.damping_down);
    integer("max_trial_steps", options.max_trial_steps);
    number("max_horizontal_step_m", options.max_horizontal_step_m);
    number("max_vertical_step_m", options.max_vertical_step_m);
    number("singularity_rcond", options.singularity_rcond);
    number("max_condition", options.max_condition);
    number("weak_condition", options.weak_condition);
    number("huber_delta_px", options.huber_delta_px);
    integer("min_views", options.min_views);
    if (values.contains("parallel")) options.parallel = py::cast<bool>(values["parallel"]);
    if (values.contains("thread_count")) {
        options.thread_count = py::cast<unsigned>(values["thread_count"]);
    }
    if (values.contains("loss")) {
        const std::string loss = py::cast<std::string>(values["loss"]);
        if (loss != "linear" && loss != "huber") {
            throw std::invalid_argument("loss must be linear or huber");
        }
        options.huber = loss == "huber";
    }
    return options;
}

// The result arrays are allocated before the GIL is dropped and written in
// place by the worker threads, so there is no intermediate buffer and no serial
// conversion pass afterwards.
struct ResultArrays {
    py::array_t<double> xyz;
    py::array_t<std::int8_t> status;
    py::array_t<std::int32_t> iterations;
    py::array_t<double> reprojection_rmse;
    py::array_t<double> max_residual;
    py::array_t<double> condition;
    py::array_t<std::int16_t> n_views;
    py::array_t<std::uint16_t> flags;

    explicit ResultArrays(py::ssize_t count)
        : xyz(py::array::ShapeContainer{count, static_cast<py::ssize_t>(3)}),
          status(count),
          iterations(count),
          reprojection_rmse(count),
          max_residual(count),
          condition(count),
          n_views(count),
          flags(count) {}

    Output output() {
        Output out;
        out.xyz = xyz.mutable_data();
        out.status = status.mutable_data();
        out.iterations = iterations.mutable_data();
        out.reprojection_rmse = reprojection_rmse.mutable_data();
        out.max_residual = max_residual.mutable_data();
        out.condition = condition.mutable_data();
        out.n_views = n_views.mutable_data();
        out.flags = flags.mutable_data();
        return out;
    }

    py::dict to_dict() {
        py::dict result;
        result["xyz"] = std::move(xyz);
        result["status"] = std::move(status);
        result["iterations"] = std::move(iterations);
        result["reprojection_rmse"] = std::move(reprojection_rmse);
        result["max_residual"] = std::move(max_residual);
        result["condition"] = std::move(condition);
        result["n_views"] = std::move(n_views);
        result["flags"] = std::move(flags);
        return result;
    }
};

py::dict triangulate_pair_native(const py::object& left_coefficients,
                                 const py::object& left_domain,
                                 const py::object& right_coefficients,
                                 const py::object& right_domain,
                                 const py::object& left_observations,
                                 const py::object& right_observations,
                                 const py::object& initial, const py::object& weights,
                                 const py::object& height_bounds,
                                 const py::dict& options_dict) {
    const Camera left = camera_from_arrays(left_coefficients, left_domain, "left camera");
    const Camera right = camera_from_arrays(right_coefficients, right_domain, "right camera");
    const InputView left_view = take_double(left_observations, {2}, "xy_left");
    const InputView right_view = take_double(right_observations, {2}, "xy_right");
    const InputView initial_view = take_double(initial, {3}, "initial");
    if (left_view.count != right_view.count || left_view.count != initial_view.count) {
        throw std::invalid_argument("pair array length mismatch");
    }
    InputView weight_view;
    if (!weights.is_none()) {
        weight_view = take_double(weights, {2}, "weights");
        if (weight_view.count != left_view.count) {
            throw std::invalid_argument("weights length mismatch");
        }
    }
    InputView bound_view;
    if (!height_bounds.is_none()) {
        bound_view = take_double(height_bounds, {2}, "height_bounds");
        if (bound_view.count != left_view.count) {
            throw std::invalid_argument("height_bounds length mismatch");
        }
    }
    const Options options = options_from_dict(options_dict);

    PairBatch batch;
    batch.count = static_cast<std::size_t>(left_view.count);
    batch.left = {left_view.data, left_view.stride};
    batch.right = {right_view.data, right_view.stride};
    batch.initial = {initial_view.data, initial_view.stride};
    batch.weights = {weight_view.data, weight_view.stride};
    batch.height_bounds = {bound_view.data, bound_view.stride};

    ResultArrays arrays(left_view.count);
    const Output output = arrays.output();
    {
        py::gil_scoped_release release;
        triangulate_pair(left, right, batch, options, output);
    }
    return arrays.to_dict();
}

py::dict triangulate_multi_native(const py::object& coefficients, const py::object& domains,
                                  const py::object& observations, const py::object& mask,
                                  const py::object& initial, const py::object& weights,
                                  const py::object& height_bounds,
                                  const py::dict& options_dict) {
    py::array_t<double, py::array::c_style | py::array::forcecast> c(coefficients);
    py::array_t<double, py::array::c_style | py::array::forcecast> d(domains);
    const py::buffer_info c_info = c.request();
    const py::buffer_info d_info = d.request();
    if (c_info.ndim != 2 || c_info.shape[1] != 90 || d_info.ndim != 2 ||
        d_info.shape[1] != 6 || c_info.shape[0] != d_info.shape[0] ||
        c_info.shape[0] < 2) {
        throw std::invalid_argument("coefficients and domains must be (views, 90) and (views, 6)");
    }
    const std::size_t views = static_cast<std::size_t>(c_info.shape[0]);
    std::vector<Camera> cameras(views);
    for (std::size_t view = 0; view < views; ++view) {
        const double* source = c.data() + view * 90;
        std::copy(source, source + 90, cameras[view].coefficients.begin());
        const double* limits = d.data() + view * 6;
        std::copy(limits, limits + 6, cameras[view].valid_domain.begin());
    }

    const InputView observation_view = take_double(
        observations, {static_cast<py::ssize_t>(views), 2}, "observations");
    const InputView initial_view = take_double(initial, {3}, "initial");
    if (initial_view.count != observation_view.count) {
        throw std::invalid_argument("initial length mismatch");
    }
    InputView weight_view;
    if (!weights.is_none()) {
        weight_view = take_double(weights, {static_cast<py::ssize_t>(views)}, "weights");
        if (weight_view.count != observation_view.count) {
            throw std::invalid_argument("weights length mismatch");
        }
    }
    InputView bound_view;
    if (!height_bounds.is_none()) {
        bound_view = take_double(height_bounds, {2}, "height_bounds");
        if (bound_view.count != observation_view.count) {
            throw std::invalid_argument("height_bounds length mismatch");
        }
    }

    py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast> mask_array;
    const std::uint8_t* mask_data = nullptr;
    std::ptrdiff_t mask_stride = 0;
    if (!mask.is_none()) {
        mask_array = py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast>(mask);
        const py::buffer_info info = mask_array.request();
        if (info.ndim != 2 || static_cast<std::size_t>(info.shape[1]) != views ||
            info.shape[0] != observation_view.count) {
            throw std::invalid_argument("mask must have shape (points, views)");
        }
        mask_data = static_cast<const std::uint8_t*>(info.ptr);
        mask_stride = static_cast<std::ptrdiff_t>(views);
    }
    const Options options = options_from_dict(options_dict);

    MultiBatch batch;
    batch.cameras = cameras.data();
    batch.views = views;
    batch.count = static_cast<std::size_t>(observation_view.count);
    batch.observations = {observation_view.data, observation_view.stride};
    batch.mask = mask_data;
    batch.mask_stride = mask_stride;
    batch.initial = {initial_view.data, initial_view.stride};
    batch.weights = {weight_view.data, weight_view.stride};
    batch.height_bounds = {bound_view.data, bound_view.stride};

    ResultArrays arrays(observation_view.count);
    const Output output = arrays.output();
    {
        py::gil_scoped_release release;
        triangulate_multi(batch, options, output);
    }
    return arrays.to_dict();
}

}  // namespace

PYBIND11_MODULE(_native, module) {
    module.doc() = "Native RPC forward-intersection kernels";
    module.def("triangulate_pair", &triangulate_pair_native,
               py::arg("left_coefficients"), py::arg("left_domain"),
               py::arg("right_coefficients"), py::arg("right_domain"),
               py::arg("left_observations"), py::arg("right_observations"),
               py::arg("initial"), py::arg("weights") = py::none(),
               py::arg("height_bounds") = py::none(), py::arg("options") = py::dict());
    module.def("triangulate_multi", &triangulate_multi_native,
               py::arg("coefficients"), py::arg("domains"), py::arg("observations"),
               py::arg("mask") = py::none(), py::arg("initial") = py::none(),
               py::arg("weights") = py::none(), py::arg("height_bounds") = py::none(),
               py::arg("options") = py::dict());
    module.def("active_kernel", &active_kernel);
    module.def("max_threads", &max_threads);
}
