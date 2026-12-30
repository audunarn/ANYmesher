#pragma once

#include <Python.h>

#include "_native_buffer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <queue>
#include <set>
#include <string>
#include <stdexcept>
#include <utility>
#include <vector>

#include <anymesher/surface_operations.hpp>

namespace anymesher_native_v2 {

constexpr const char* kGeometryLimitedPrefix = "ANYMESHER_NATIVE_V2_GEOMETRY_LIMITED:";
constexpr const char* kPredicateUncertainPrefix = "ANYMESHER_NATIVE_V2_PREDICATE_UNCERTAIN:";

struct PythonOrientationFailure {};

inline bool call_orientation_oracle(
    PyObject* oracle,
    const Point& a,
    const Point& b,
    const Point& c,
    long double& result) {
    PyObject* first = Py_BuildValue("(dd)", a[0], a[1]);
    PyObject* second = Py_BuildValue("(dd)", b[0], b[1]);
    PyObject* third = Py_BuildValue("(dd)", c[0], c[1]);
    if (first == nullptr || second == nullptr || third == nullptr) {
        Py_XDECREF(first);
        Py_XDECREF(second);
        Py_XDECREF(third);
        return false;
    }
    PyObject* value = PyObject_CallFunctionObjArgs(
        oracle, first, second, third, nullptr);
    Py_DECREF(first);
    Py_DECREF(second);
    Py_DECREF(third);
    if (value == nullptr) {
        return false;
    }
    PyObject* numeric = PyNumber_Float(value);
    Py_DECREF(value);
    if (numeric == nullptr) {
        return false;
    }
    const double converted = PyFloat_AsDouble(numeric);
    Py_DECREF(numeric);
    if (PyErr_Occurred()) {
        return false;
    }
    if (!std::isfinite(converted)) {
        PyErr_SetString(
            PyExc_ValueError,
            "local-edge-flip orientation oracle returned a non-finite value");
        return false;
    }
    result = static_cast<long double>(converted);
    return true;
}

inline bool insertion_checkpoint(PyObject* callback, const char* phase) {
    // Called with the GIL held. Never replace an exception from the host.
    if (PyErr_CheckSignals() != 0) return false;
    if (callback != nullptr && callback != Py_None) {
        PyObject* result = PyObject_CallFunction(callback, "s", phase);
        if (result == nullptr) return false;
        Py_DECREF(result);
    }
    return true;
}

class SignalAwareGilRelease {
public:
    explicit SignalAwareGilRelease(
        PyObject* callback = nullptr,
        const char* phase = "native-v2 compiled insertion work")
        : callback_(callback), phase_(phase), state_(PyEval_SaveThread()) {}
    ~SignalAwareGilRelease() {
        if (state_ != nullptr) {
            PyEval_RestoreThread(state_);
        }
    }
    bool interrupted() {
        PyEval_RestoreThread(state_);
        state_ = nullptr;
        if (!insertion_checkpoint(callback_, phase_)) {
            return true;
        }
        state_ = PyEval_SaveThread();
        return false;
    }
    bool adaptive_orientation(
        PyObject* oracle,
        const Point& a,
        const Point& b,
        const Point& c,
        long double& result) {
        PyEval_RestoreThread(state_);
        state_ = nullptr;
        const bool success = call_orientation_oracle(oracle, a, b, c, result);
        state_ = PyEval_SaveThread();
        return success;
    }

private:
    PyObject* callback_;
    const char* phase_;
    PyThreadState* state_;
};

struct HeldBuffer {
    Py_buffer value{};
    bool held = false;
    ~HeldBuffer() {
        if (held) {
            PyBuffer_Release(&value);
        }
    }
};

inline bool native_format(const char* format, char code) {
    if (format == nullptr) {
        return false;
    }
    return format[0] == code ||
           ((format[0] == '=' || format[0] == '@') && format[1] == code);
}

inline bool acquire_matrix(
    PyObject* object,
    HeldBuffer& buffer,
    Py_ssize_t columns,
    Py_ssize_t itemsize,
    char format,
    const char* label) {
    if (PyObject_GetBuffer(object, &buffer.value, PyBUF_FORMAT | PyBUF_ND | PyBUF_STRIDES) != 0) {
        return false;
    }
    buffer.held = true;
    const bool format_matches = format == 'q'
        ? (native_format(buffer.value.format, 'q') || native_format(buffer.value.format, 'l'))
        : native_format(buffer.value.format, format);
    if (buffer.value.ndim != 2 || buffer.value.shape[1] != columns ||
        buffer.value.itemsize != itemsize || !format_matches ||
        !PyBuffer_IsContiguous(&buffer.value, 'C')) {
        PyErr_Format(PyExc_TypeError, "%s has the wrong native contiguous matrix layout", label);
        return false;
    }
    return true;
}

inline double double_at(const Py_buffer& view, Py_ssize_t row, Py_ssize_t column) {
    return anymesher_buffer::scalar_at<double>(view, row, column);
}

inline Index index_at(const Py_buffer& view, Py_ssize_t row, Py_ssize_t column) {
    return anymesher_buffer::scalar_at<Index>(view, row, column);
}

inline double double_vector_at(const Py_buffer& view, Py_ssize_t row) {
    return anymesher_buffer::scalar_at<double>(view, row);
}

// Live callbacks are evaluated only while the guard holds the GIL.
struct AdaptiveOrientation {
    SignalAwareGilRelease& gil;
    PyObject* orientation_oracle;

    long double operator()(const Point& a, const Point& b, const Point& c) const {
        try {
            return orient(a, b, c);
        } catch (const PredicateUncertain&) {
            long double result = 0.0L;
            if (!gil.adaptive_orientation(orientation_oracle, a, b, c, result)) {
                throw PythonOrientationFailure{};
            }
            return result;
        }
    }
};

inline PyObject* py_metric_lengths(PyObject*, PyObject* args) {
    PyObject* points_object = nullptr;
    PyObject* edges_object = nullptr;
    PyObject* tensors_object = nullptr;
    if (!PyArg_ParseTuple(args, "OOO:native_v2_metric_lengths", &points_object, &edges_object, &tensors_object)) {
        return nullptr;
    }
    HeldBuffer points_buffer;
    HeldBuffer edges_buffer;
    HeldBuffer tensors_buffer;
    if (!acquire_matrix(points_object, points_buffer, 2, sizeof(double), 'd', "points") ||
        !acquire_matrix(edges_object, edges_buffer, 2, sizeof(Index), 'q', "edges") ||
        !acquire_matrix(tensors_object, tensors_buffer, 3, sizeof(double), 'd', "tensors")) {
        return nullptr;
    }
    const Py_ssize_t point_count = points_buffer.value.shape[0];
    if (tensors_buffer.value.shape[0] != point_count) {
        PyErr_SetString(PyExc_ValueError, "one compressed metric tensor is required per point");
        return nullptr;
    }
    std::vector<double> values(static_cast<std::size_t>(edges_buffer.value.shape[0]));
    bool invalid = false;
    bool interrupted = false;
    {
      SignalAwareGilRelease gil;
      metric_lengths(point_count, edges_buffer.value.shape[0],
          [&](Index r, int c) { return index_at(edges_buffer.value, r, c); },
          [&](Index r, int c) { return double_at(points_buffer.value, r, c); },
          [&](Index r, int c) { return double_at(tensors_buffer.value, r, c); },
          [&] { return gil.interrupted(); }, values, invalid, interrupted);
    }
    if (interrupted) {
        return nullptr;
    }
    if (invalid) {
        PyErr_SetString(PyExc_ValueError, "metric edge index is out of range");
        return nullptr;
    }
    PyObject* result = PyList_New(static_cast<Py_ssize_t>(values.size()));
    if (result == nullptr) {
        return nullptr;
    }
    for (Py_ssize_t row = 0; row < static_cast<Py_ssize_t>(values.size()); ++row) {
        PyObject* value = PyFloat_FromDouble(values[static_cast<std::size_t>(row)]);
        if (value == nullptr) {
            Py_DECREF(result);
            return nullptr;
        }
        PyList_SET_ITEM(result, row, value);
    }
    return result;
}

inline PyObject* py_gradation_limit(PyObject*, PyObject* args) {
    PyObject* points_object = nullptr;
    PyObject* edges_object = nullptr;
    PyObject* values_object = nullptr;
    double growth = 0.0;
    int max_iterations = 0;
    PyObject* cancellation = Py_None;
    if (!PyArg_ParseTuple(args, "OOOdi|O:native_v2_gradation_limit", &points_object, &edges_object, &values_object, &growth, &max_iterations, &cancellation)) {
        return nullptr;
    }
    if (cancellation != Py_None && !PyCallable_Check(cancellation)) {
        PyErr_SetString(PyExc_TypeError, "gradation cancellation must be callable");
        return nullptr;
    }
    if (!insertion_checkpoint(cancellation, "native-v2 compiled gradation prepare")) return nullptr;
    HeldBuffer points_buffer;
    HeldBuffer edges_buffer;
    HeldBuffer values_buffer;
    if (!acquire_matrix(points_object, points_buffer, 2, sizeof(double), 'd', "points") ||
        !acquire_matrix(edges_object, edges_buffer, 2, sizeof(Index), 'q', "edges")) {
        return nullptr;
    }
    if (PyObject_GetBuffer(values_object, &values_buffer.value, PyBUF_FORMAT | PyBUF_ND | PyBUF_STRIDES) != 0) {
        return nullptr;
    }
    values_buffer.held = true;
    if (values_buffer.value.ndim != 1 || values_buffer.value.itemsize != sizeof(double) ||
        !native_format(values_buffer.value.format, 'd') ||
        values_buffer.value.shape[0] != points_buffer.value.shape[0] ||
        !PyBuffer_IsContiguous(&values_buffer.value, 'C') || growth <= 1.0 || max_iterations < 1) {
        PyErr_SetString(PyExc_ValueError, "gradation inputs are invalid");
        return nullptr;
    }
    std::vector<double> values(static_cast<std::size_t>(values_buffer.value.shape[0]));
    for (Py_ssize_t row = 0; row < values_buffer.value.shape[0]; ++row) {
        if (static_cast<std::size_t>(row) % kSignalCheckInterval == 0 && !insertion_checkpoint(cancellation, "native-v2 compiled gradation input")) {
            return nullptr;
        }
        values[static_cast<std::size_t>(row)] = double_vector_at(values_buffer.value, row);
    }
    int iterations = 0;
    bool invalid = false;
    bool interrupted = false;
    {
      SignalAwareGilRelease gil(cancellation, "native-v2 compiled gradation work");
      gradation_limit(edges_buffer.value.shape[0],
          [&](Index r, int c) { return index_at(edges_buffer.value, r, c); },
          [&](Index r, int c) { return double_at(points_buffer.value, r, c); },
          growth, max_iterations, [&] { return gil.interrupted(); },
          values, iterations, invalid, interrupted);
    }
    if (interrupted) {
        return nullptr;
    }
    if (invalid) {
        PyErr_SetString(PyExc_ValueError, "gradation edge index is out of range");
        return nullptr;
    }
    PyObject* rows = PyList_New(static_cast<Py_ssize_t>(values.size()));
    if (rows == nullptr) {
        return nullptr;
    }
    for (Py_ssize_t row = 0; row < static_cast<Py_ssize_t>(values.size()); ++row) {
        if (static_cast<std::size_t>(row) % kSignalCheckInterval == 0 && !insertion_checkpoint(cancellation, "native-v2 compiled gradation output")) {
            Py_DECREF(rows);
            return nullptr;
        }
        PyObject* value = PyFloat_FromDouble(values[static_cast<std::size_t>(row)]);
        if (value == nullptr) {
            Py_DECREF(rows);
            return nullptr;
        }
        PyList_SET_ITEM(rows, row, value);
    }
    return Py_BuildValue("Ni", rows, std::min(iterations, max_iterations));
}

#include "_native_t3_storage.hpp"

inline PyObject* py_mutable_t3_insert(PyObject*, PyObject* args) {
    PyObject* points_object = nullptr;
    PyObject* triangles_object = nullptr;
    PyObject* protected_object = nullptr;
    PyObject* orientation_oracle = nullptr;
    double candidate_x = 0.0;
    double candidate_y = 0.0;
    PyObject* snapshot_object = Py_None;
    PyObject* cancellation = Py_None;
    if (!PyArg_ParseTuple(args, "OOOOdd|OO:native_v2_mutable_t3_insert", &points_object, &triangles_object, &protected_object, &orientation_oracle, &candidate_x, &candidate_y, &snapshot_object, &cancellation)) {
        return nullptr;
    }
    if (cancellation != Py_None && !PyCallable_Check(cancellation)) {
        PyErr_SetString(PyExc_TypeError, "insertion cancellation must be callable");
        return nullptr;
    }
    if (!insertion_checkpoint(cancellation, "native-v2 compiled insertion prepare")) return nullptr;
    const T3IncidenceSnapshot* snapshot = nullptr;
    if (snapshot_object != Py_None) {
        snapshot = t3_snapshot(snapshot_object);
        if (snapshot == nullptr) return nullptr;
    }
    if (!PyCallable_Check(orientation_oracle)) {
        PyErr_SetString(PyExc_TypeError, "native_v2_mutable_t3_insert requires its internal orientation oracle");
        return nullptr;
    }
    HeldBuffer points_buffer;
    HeldBuffer triangles_buffer;
    HeldBuffer protected_buffer;
    if (!acquire_matrix(points_object, points_buffer, 2, sizeof(double), 'd', "points") ||
        !acquire_matrix(triangles_object, triangles_buffer, 3, sizeof(Index), 'q', "triangles") ||
        !acquire_matrix(protected_object, protected_buffer, 2, sizeof(Index), 'q', "protected_edges")) {
        return nullptr;
    }
    // Complete binding before any canonicalization can request predicate fallback.
    if (snapshot != nullptr && !require_t3_connectivity(*snapshot, triangles_buffer.value, cancellation)) return nullptr;
    std::vector<Point> points;
    std::vector<Triangle> triangles;
    std::set<Edge> protected_edges;
    try {
        points.reserve(static_cast<std::size_t>(points_buffer.value.shape[0] + 1));
        for (Py_ssize_t row = 0; row < points_buffer.value.shape[0]; ++row) {
            if (static_cast<std::size_t>(row) % kSignalCheckInterval == 0 && !insertion_checkpoint(cancellation, "native-v2 compiled insertion points")) {
                return nullptr;
            }
            points.push_back({double_at(points_buffer.value, row, 0), double_at(points_buffer.value, row, 1)});
        }
        for (Py_ssize_t row = 0; row < triangles_buffer.value.shape[0]; ++row) {
            if (static_cast<std::size_t>(row) % kSignalCheckInterval == 0 && !insertion_checkpoint(cancellation, "native-v2 compiled insertion cells")) {
                return nullptr;
            }
            Triangle value = snapshot != nullptr
                ? snapshot->triangles[static_cast<std::size_t>(row)]
                : Triangle{index_at(triangles_buffer.value, row, 0), index_at(triangles_buffer.value, row, 1), index_at(triangles_buffer.value, row, 2)};
            if (*std::min_element(value.begin(), value.end()) < 0 || *std::max_element(value.begin(), value.end()) >= static_cast<Index>(points.size())) {
                throw std::runtime_error("mutable T3 connectivity is out of range");
            }
            triangles.push_back(canonical(value, points));
        }
        for (Py_ssize_t row = 0; row < protected_buffer.value.shape[0]; ++row) {
            if (static_cast<std::size_t>(row) % kSignalCheckInterval == 0 && !insertion_checkpoint(cancellation, "native-v2 compiled insertion protected")) {
                return nullptr;
            }
            const Index first = index_at(protected_buffer.value, row, 0);
            const Index second = index_at(protected_buffer.value, row, 1);
            if (first < 0 || second < 0 || first >= static_cast<Index>(points.size()) || second >= static_cast<Index>(points.size()) || first == second) {
                throw std::runtime_error("protected edge is invalid");
            }
            protected_edges.insert(edge(first, second));
        }
    } catch (const PredicateUncertain& error) {
        PyErr_Format(PyExc_RuntimeError, "%s%s", kPredicateUncertainPrefix, error.what());
        return nullptr;
    } catch (const std::exception& error) {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }
    const Point candidate{candidate_x, candidate_y};
    std::vector<Triangle> result;
    std::size_t removed_count = 0;
    std::size_t added_count = 0;
    std::string error;
    bool interrupted = false;
    try {
      SignalAwareGilRelease gil(cancellation);
      insert_t3(points, triangles, protected_edges, snapshot, candidate,
                AdaptiveOrientation{gil, orientation_oracle}, [&] { return gil.interrupted(); },
                result, removed_count, added_count);
    } catch (const SignalInterrupted&) {
        interrupted = true;
    } catch (const PythonOrientationFailure&) {
        return nullptr;
    } catch (const PredicateUncertain& caught) {
        error = std::string(kPredicateUncertainPrefix) + caught.what();
    } catch (const GeometryLimited& caught) {
        error = std::string(kGeometryLimitedPrefix) + caught.what();
    } catch (const std::exception& caught) {
        error = caught.what();
    }
    if (interrupted) {
        return nullptr;
    }
    if (!error.empty()) {
        PyErr_SetString(PyExc_RuntimeError, error.c_str());
        return nullptr;
    }
    PyObject* rows = PyList_New(static_cast<Py_ssize_t>(result.size()));
    if (rows == nullptr) {
        return nullptr;
    }
    for (Py_ssize_t row = 0; row < static_cast<Py_ssize_t>(result.size()); ++row) {
        if (static_cast<std::size_t>(row) % kSignalCheckInterval == 0 && !insertion_checkpoint(cancellation, "native-v2 compiled insertion output")) {
            Py_DECREF(rows);
            return nullptr;
        }
        const Triangle& value = result[static_cast<std::size_t>(row)];
        PyObject* tuple = Py_BuildValue("(LLL)", static_cast<long long>(value[0]), static_cast<long long>(value[1]), static_cast<long long>(value[2]));
        if (tuple == nullptr) {
            Py_DECREF(rows);
            return nullptr;
        }
        PyList_SET_ITEM(rows, row, tuple);
    }
    PyObject* diagnostics = Py_BuildValue(
        "{s:K,s:K,s:O}",
        "removed_triangles", static_cast<unsigned long long>(removed_count),
        "added_triangles", static_cast<unsigned long long>(added_count),
        "native", Py_True);
    if (diagnostics == nullptr) {
        Py_DECREF(rows);
        return nullptr;
    }
    return Py_BuildValue("NN", rows, diagnostics);
}

inline PyObject* py_local_edge_flip(PyObject*, PyObject* args) {
    PyObject* points_object = nullptr;
    PyObject* triangles_object = nullptr;
    PyObject* protected_object = nullptr;
    PyObject* metrics_object = nullptr;
    PyObject* orientation_oracle = nullptr;
    long long flip_limit = 0;
    if (!PyArg_ParseTuple(
            args, "OOOOOL:native_v2_local_edge_flip",
            &points_object, &triangles_object, &protected_object,
            &metrics_object, &orientation_oracle, &flip_limit)) {
        return nullptr;
    }
    if (!PyCallable_Check(orientation_oracle)) {
        PyErr_SetString(
            PyExc_TypeError,
            "native_v2_local_edge_flip requires its internal orientation oracle");
        return nullptr;
    }
    if (flip_limit < 0) {
        PyErr_SetString(PyExc_ValueError, "flip_limit must be non-negative");
        return nullptr;
    }
    HeldBuffer points_buffer;
    HeldBuffer triangles_buffer;
    HeldBuffer protected_buffer;
    HeldBuffer metrics_buffer;
    if (!acquire_matrix(points_object, points_buffer, 2, sizeof(double), 'd', "points") ||
        !acquire_matrix(triangles_object, triangles_buffer, 3, sizeof(Index), 'q', "triangles") ||
        !acquire_matrix(protected_object, protected_buffer, 2, sizeof(Index), 'q', "protected_edges") ||
        !acquire_matrix(metrics_object, metrics_buffer, 4, sizeof(double), 'd', "metrics")) {
        return nullptr;
    }
    if (metrics_buffer.value.shape[0] != points_buffer.value.shape[0]) {
        PyErr_SetString(PyExc_ValueError, "one 2x2 metric is required per point");
        return nullptr;
    }

    const std::size_t point_count = static_cast<std::size_t>(points_buffer.value.shape[0]);
    const std::size_t triangle_count = static_cast<std::size_t>(triangles_buffer.value.shape[0]);
    const std::size_t protected_count = static_cast<std::size_t>(protected_buffer.value.shape[0]);
    std::vector<Point> points(point_count);
    std::vector<Triangle> triangles(triangle_count);
    std::vector<Metric2> metrics(point_count);
    std::set<Edge> protected_edges;
    try {
        for (std::size_t row = 0; row < point_count; ++row) {
            if (row > 0 && row % kSignalCheckInterval == 0 && PyErr_CheckSignals() != 0) return nullptr;
            points[row] = Point{
                double_at(points_buffer.value, row, 0), double_at(points_buffer.value, row, 1)};
            metrics[row] = Metric2{
                double_at(metrics_buffer.value, row, 0), double_at(metrics_buffer.value, row, 1),
                double_at(metrics_buffer.value, row, 2), double_at(metrics_buffer.value, row, 3)};
        }
        for (std::size_t row = 0; row < triangle_count; ++row) {
            if (row > 0 && row % kSignalCheckInterval == 0 && PyErr_CheckSignals() != 0) return nullptr;
            Triangle triangle{
                index_at(triangles_buffer.value, row, 0),
                index_at(triangles_buffer.value, row, 1),
                index_at(triangles_buffer.value, row, 2)};
            std::set<Index> unique(triangle.begin(), triangle.end());
            for (const Index node : triangle) {
                if (node < 0 || static_cast<std::size_t>(node) >= point_count) {
                    throw std::runtime_error("local-edge-flip triangle index is out of range");
                }
            }
            if (unique.size() != 3) throw std::runtime_error("local-edge-flip triangle repeats a node");
            const auto& first = points[static_cast<std::size_t>(triangle[0])];
            const auto& second = points[static_cast<std::size_t>(triangle[1])];
            const auto& third = points[static_cast<std::size_t>(triangle[2])];
            long double orientation = 0.0L;
            try {
                orientation = orient(first, second, third);
            } catch (const PredicateUncertain&) {
                if (!call_orientation_oracle(
                        orientation_oracle, first, second, third, orientation)) {
                    throw PythonOrientationFailure{};
                }
            }
            if (orientation == 0.0L) throw std::runtime_error("local-edge-flip triangle has zero area");
            if (orientation < 0.0L) std::swap(triangle[1], triangle[2]);
            triangles[row] = triangle;
        }
        for (std::size_t row = 0; row < protected_count; ++row) {
            const Index first = index_at(protected_buffer.value, row, 0);
            const Index second = index_at(protected_buffer.value, row, 1);
            if (first < 0 || second < 0 || first == second ||
                static_cast<std::size_t>(first) >= point_count ||
                static_cast<std::size_t>(second) >= point_count) {
                throw std::runtime_error("local-edge-flip protected edge is invalid");
            }
            protected_edges.insert(flip_edge(first, second));
        }
    } catch (const PythonOrientationFailure&) {
        return nullptr;
    } catch (const std::exception& error) {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }

    std::size_t flip_count = 0;
    std::size_t queue_visits = 0;
    bool converged = true;
    bool interrupted = false;
    try {
        SignalAwareGilRelease gil;
        local_edge_flip(points, triangles, metrics, protected_edges, flip_limit,
                        AdaptiveOrientation{gil, orientation_oracle}, [&] { return gil.interrupted(); },
                        flip_count, queue_visits, converged, interrupted);
    } catch (const PythonOrientationFailure&) {
        return nullptr;
    } catch (const std::exception& error) {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }
    if (interrupted) return nullptr;

    PyObject* rows = PyList_New(static_cast<Py_ssize_t>(triangles.size()));
    if (rows == nullptr) return nullptr;
    for (Py_ssize_t row = 0; row < static_cast<Py_ssize_t>(triangles.size()); ++row) {
        if (row > 0 && static_cast<std::size_t>(row) % kSignalCheckInterval == 0 && PyErr_CheckSignals() != 0) {
            Py_DECREF(rows);
            return nullptr;
        }
        const Triangle& triangle = triangles[static_cast<std::size_t>(row)];
        PyObject* tuple = Py_BuildValue(
            "(LLL)", static_cast<long long>(triangle[0]),
            static_cast<long long>(triangle[1]), static_cast<long long>(triangle[2]));
        if (tuple == nullptr) {
            Py_DECREF(rows);
            return nullptr;
        }
        PyList_SET_ITEM(rows, row, tuple);
    }
    PyObject* diagnostics = Py_BuildValue(
        "{s:K,s:K,s:O}",
        "flip_count", static_cast<unsigned long long>(flip_count),
        "queue_visits", static_cast<unsigned long long>(queue_visits),
        "converged", converged ? Py_True : Py_False);
    if (diagnostics == nullptr) {
        Py_DECREF(rows);
        return nullptr;
    }
    return Py_BuildValue("NN", rows, diagnostics);
}

inline PyObject* py_constrained_smoothing(PyObject*, PyObject* args) {
    PyObject* points_object = nullptr;
    PyObject* cells_object = nullptr;
    PyObject* fixed_object = nullptr;
    PyObject* constraints_object = nullptr;
    PyObject* metrics_object = nullptr;
    PyObject* orientation_oracle = nullptr;
    int preserve_boundary = 0;
    int iteration_limit = 0;
    double relaxation = 0.0;
    if (!PyArg_ParseTuple(
            args, "OOOOOOiid:native_v2_constrained_smoothing",
            &points_object, &cells_object, &fixed_object, &constraints_object,
            &metrics_object, &orientation_oracle, &preserve_boundary,
            &iteration_limit, &relaxation)) {
        return nullptr;
    }
    if (!PyCallable_Check(orientation_oracle)) {
        PyErr_SetString(
            PyExc_TypeError,
            "native_v2_constrained_smoothing requires its internal orientation oracle");
        return nullptr;
    }
    if (iteration_limit < 0 || !std::isfinite(relaxation) ||
        !(relaxation > 0.0 && relaxation <= 1.0)) {
        PyErr_SetString(PyExc_ValueError, "native constrained-smoothing controls are invalid");
        return nullptr;
    }
    HeldBuffer points_buffer;
    HeldBuffer cells_buffer;
    HeldBuffer fixed_buffer;
    HeldBuffer constraints_buffer;
    HeldBuffer metrics_buffer;
    if (!acquire_matrix(points_object, points_buffer, 2, sizeof(double), 'd', "points") ||
        !acquire_matrix(cells_object, cells_buffer, 4, sizeof(Index), 'q', "cells") ||
        !acquire_matrix(fixed_object, fixed_buffer, 1, sizeof(Index), 'q', "fixed_nodes") ||
        !acquire_matrix(constraints_object, constraints_buffer, 2, sizeof(Index), 'q', "constrained_edges") ||
        !acquire_matrix(metrics_object, metrics_buffer, 4, sizeof(double), 'd', "metrics")) {
        return nullptr;
    }
    if (metrics_buffer.value.shape[0] != points_buffer.value.shape[0]) {
        PyErr_SetString(PyExc_ValueError, "one 2x2 smoothing metric is required per point");
        return nullptr;
    }

    const std::size_t point_count = static_cast<std::size_t>(points_buffer.value.shape[0]);
    const std::size_t cell_count = static_cast<std::size_t>(cells_buffer.value.shape[0]);
    std::vector<Point> points(point_count);
    std::vector<Metric2> metrics(point_count);
    std::vector<SmoothCell> cells(cell_count);
    std::vector<std::set<Index>> neighbors(point_count);
    std::vector<std::set<std::size_t>> incident_cells(point_count);
    std::map<Edge, std::size_t> incidence;
    std::set<Index> fixed;
    try {
        for (std::size_t row = 0; row < point_count; ++row) {
            if (row > 0 && row % kSignalCheckInterval == 0 && PyErr_CheckSignals() != 0) return nullptr;
            points[row] = Point{
                double_at(points_buffer.value, row, 0), double_at(points_buffer.value, row, 1)};
            metrics[row] = Metric2{
                double_at(metrics_buffer.value, row, 0), double_at(metrics_buffer.value, row, 1),
                double_at(metrics_buffer.value, row, 2), double_at(metrics_buffer.value, row, 3)};
            const double m00 = metrics[row][0];
            const double m01 = 0.5 * (metrics[row][1] + metrics[row][2]);
            const double m11 = metrics[row][3];
            if (!std::isfinite(m00) || !std::isfinite(m01) || !std::isfinite(m11) ||
                !(m00 > 0.0) || !(m00 * m11 - m01 * m01 > 0.0)) {
                throw std::runtime_error("smoothing metric is not positive definite");
            }
        }
        const auto held_orient = [&](const Point& a, const Point& b, const Point& c) {
            try {
                return orient(a, b, c);
            } catch (const PredicateUncertain&) {
                long double result = 0.0L;
                if (!call_orientation_oracle(orientation_oracle, a, b, c, result)) {
                    throw PythonOrientationFailure{};
                }
                return result;
            }
        };
        for (std::size_t row = 0; row < cell_count; ++row) {
            if (row > 0 && row % kSignalCheckInterval == 0 && PyErr_CheckSignals() != 0) return nullptr;
            SmoothCell cell;
            cell.size = index_at(cells_buffer.value, row, 3) == -1 ? 3 : 4;
            std::set<Index> unique;
            for (int column = 0; column < cell.size; ++column) {
                const Index node = index_at(cells_buffer.value, row, column);
                if (node < 0 || static_cast<std::size_t>(node) >= point_count) {
                    throw std::runtime_error("smoothing cell index is out of range");
                }
                cell.nodes[static_cast<std::size_t>(column)] = node;
                unique.insert(node);
                incident_cells[static_cast<std::size_t>(node)].insert(row);
            }
            if (unique.size() != static_cast<std::size_t>(cell.size)) {
                throw std::runtime_error("smoothing cell repeats a node");
            }
            bool positive = true;
            bool negative = true;
            for (int column = 0; column < cell.size; ++column) {
                const Index previous = cell.nodes[static_cast<std::size_t>((column + cell.size - 1) % cell.size)];
                const Index current = cell.nodes[static_cast<std::size_t>(column)];
                const Index next = cell.nodes[static_cast<std::size_t>((column + 1) % cell.size)];
                const long double turn = held_orient(points[previous], points[current], points[next]);
                positive = positive && turn > 0.0L;
                negative = negative && turn < 0.0L;
                const Edge made_edge = flip_edge(current, next);
                incidence[made_edge] += 1;
                neighbors[static_cast<std::size_t>(current)].insert(next);
                neighbors[static_cast<std::size_t>(next)].insert(current);
            }
            if (!positive && !negative) {
                throw std::runtime_error("smoothing cell is degenerate, concave, or self-intersecting");
            }
            cell.sign = positive ? 1 : -1;
            cells[row] = cell;
        }
        for (Py_ssize_t row = 0; row < fixed_buffer.value.shape[0]; ++row) {
            const Index node = index_at(fixed_buffer.value, row, 0);
            if (node < 0 || static_cast<std::size_t>(node) >= point_count) {
                throw std::runtime_error("fixed smoothing node is out of range");
            }
            fixed.insert(node);
        }
        for (Py_ssize_t row = 0; row < constraints_buffer.value.shape[0]; ++row) {
            const Index first = index_at(constraints_buffer.value, row, 0);
            const Index second = index_at(constraints_buffer.value, row, 1);
            if (first < 0 || second < 0 || first == second ||
                static_cast<std::size_t>(first) >= point_count ||
                static_cast<std::size_t>(second) >= point_count) {
                throw std::runtime_error("constrained smoothing edge is invalid");
            }
            fixed.insert(first);
            fixed.insert(second);
        }
        if (preserve_boundary != 0) {
            for (const auto& item : incidence) {
                if (item.second == 1) {
                    fixed.insert(item.first.first);
                    fixed.insert(item.first.second);
                }
            }
        }
    } catch (const PythonOrientationFailure&) {
        return nullptr;
    } catch (const std::exception& error) {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }

    std::size_t accepted = 0;
    std::size_t rejected = 0;
    std::set<Index> moved;
    int iterations_run = 0;
    bool converged = cells.empty() || iteration_limit == 0;
    bool interrupted = false;
    try {
        SignalAwareGilRelease gil;
        constrained_smoothing(points, metrics, cells, neighbors, incident_cells, fixed,
            iteration_limit, relaxation, AdaptiveOrientation{gil, orientation_oracle},
            [&] { return gil.interrupted(); }, accepted, rejected, moved, iterations_run, converged);
    } catch (const SignalInterrupted&) {
        interrupted = true;
    } catch (const PythonOrientationFailure&) {
        return nullptr;
    } catch (const std::exception& error) {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }
    if (interrupted) return nullptr;

    PyObject* point_result = PyList_New(static_cast<Py_ssize_t>(points.size()));
    if (point_result == nullptr) return nullptr;
    for (Py_ssize_t row = 0; row < static_cast<Py_ssize_t>(points.size()); ++row) {
        PyObject* value = Py_BuildValue("(dd)", points[static_cast<std::size_t>(row)][0], points[static_cast<std::size_t>(row)][1]);
        if (value == nullptr) {
            Py_DECREF(point_result);
            return nullptr;
        }
        PyList_SET_ITEM(point_result, row, value);
    }
    PyObject* moved_result = PyList_New(static_cast<Py_ssize_t>(moved.size()));
    if (moved_result == nullptr) {
        Py_DECREF(point_result);
        return nullptr;
    }
    Py_ssize_t moved_row = 0;
    for (const Index node : moved) {
        PyObject* value = PyLong_FromLongLong(node);
        if (value == nullptr) {
            Py_DECREF(point_result);
            Py_DECREF(moved_result);
            return nullptr;
        }
        PyList_SET_ITEM(moved_result, moved_row++, value);
    }
    PyObject* diagnostics = Py_BuildValue(
        "{s:i,s:K,s:K,s:O}",
        "iterations", iterations_run,
        "accepted_moves", static_cast<unsigned long long>(accepted),
        "rejected_moves", static_cast<unsigned long long>(rejected),
        "converged", converged ? Py_True : Py_False);
    if (diagnostics == nullptr) {
        Py_DECREF(point_result);
        Py_DECREF(moved_result);
        return nullptr;
    }
    return Py_BuildValue("NNN", point_result, moved_result, diagnostics);
}

}  // namespace anymesher_native_v2
