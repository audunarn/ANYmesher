#pragma once

#include <Python.h>

#include "_native_buffer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "_triangulation_native.hpp"
#include <anymesher/quality_operations.hpp>

namespace anymesher_quality_native {

class QualitySignalAwareGilRelease {
public:
    QualitySignalAwareGilRelease() : state_(PyEval_SaveThread()) {}
    ~QualitySignalAwareGilRelease() {
        if (state_ != nullptr) PyEval_RestoreThread(state_);
    }
    bool interrupted() {
        PyEval_RestoreThread(state_);
        state_ = nullptr;
        if (PyErr_CheckSignals() != 0) return true;
        state_ = PyEval_SaveThread();
        return false;
    }

private:
    PyThreadState* state_ = nullptr;
};

struct Buffer {
    Py_buffer view{};
    bool held = false;
    ~Buffer() {
        if (held) {
            PyBuffer_Release(&view);
        }
    }
};

using anymesher_buffer::integer_at;
using anymesher_buffer::is_integer;

inline bool acquire_matrix(
    PyObject* object,
    Buffer& buffer,
    Py_ssize_t columns,
    bool floating,
    const char* name) {
    if (PyObject_GetBuffer(
            object,
            &buffer.view,
            PyBUF_FORMAT | PyBUF_ND | PyBUF_STRIDES) < 0) {
        return false;
    }
    buffer.held = true;
    const bool shape = buffer.view.ndim == 2 && buffer.view.shape != nullptr &&
                       buffer.view.strides != nullptr &&
                       buffer.view.shape[1] == columns;
    const bool type = floating
        ? buffer.view.itemsize == static_cast<Py_ssize_t>(sizeof(double)) &&
              buffer.view.format != nullptr &&
              (buffer.view.format[0] == 'd' ||
               ((buffer.view.format[0] == '=' || buffer.view.format[0] == '@') &&
                buffer.view.format[1] == 'd'))
        : is_integer(buffer.view);
    if (!shape || !type) {
        PyErr_Format(PyExc_TypeError, "%s has an invalid native buffer", name);
        return false;
    }
    return true;
}

inline bool acquire_vector(PyObject* object, Buffer& buffer, const char* name) {
    if (PyObject_GetBuffer(
            object,
            &buffer.view,
            PyBUF_FORMAT | PyBUF_ND | PyBUF_STRIDES) < 0) {
        return false;
    }
    buffer.held = true;
    if (buffer.view.ndim != 1 || buffer.view.shape == nullptr ||
        buffer.view.strides == nullptr || !is_integer(buffer.view)) {
        PyErr_Format(PyExc_TypeError, "%s has an invalid native buffer", name);
        return false;
    }
    return true;
}

inline double floating_at(const Py_buffer& view, Py_ssize_t row, Py_ssize_t column) {
    return anymesher_buffer::scalar_at<double>(view, row, column);
}

inline std::vector<Point> load_points(const Py_buffer& view) {
    std::vector<Point> points;
    points.reserve(static_cast<std::size_t>(view.shape[0]));
    for (Py_ssize_t row = 0; row < view.shape[0]; ++row) {
        points.push_back({floating_at(view, row, 0), floating_at(view, row, 1)});
    }
    return points;
}

inline std::vector<Index> load_vector(const Py_buffer& view, Index limit, const char* name) {
    std::vector<Index> values;
    values.reserve(static_cast<std::size_t>(view.shape[0]));
    for (Py_ssize_t row = 0; row < view.shape[0]; ++row) {
        const Index value = integer_at(view, row);
        if (value < 0 || value >= limit) {
            throw std::runtime_error(std::string(name) + " references an invalid row");
        }
        values.push_back(value);
    }
    return values;
}

inline std::vector<std::vector<Index>> load_holes(
    const Py_buffer& indices,
    const Py_buffer& offsets,
    Index point_count) {
    if (offsets.shape[0] < 1 || integer_at(offsets, 0) != 0 ||
        integer_at(offsets, offsets.shape[0] - 1) != indices.shape[0]) {
        throw std::runtime_error("hole offsets are invalid");
    }
    std::vector<std::vector<Index>> holes;
    for (Py_ssize_t number = 0; number + 1 < offsets.shape[0]; ++number) {
        const Index start = integer_at(offsets, number);
        const Index end = integer_at(offsets, number + 1);
        if (start < 0 || end < start || end > indices.shape[0]) {
            throw std::runtime_error("hole offsets are invalid");
        }
        std::vector<Index> hole;
        for (Index row = start; row < end; ++row) {
            const Index value = integer_at(indices, static_cast<Py_ssize_t>(row));
            if (value < 0 || value >= point_count) {
                throw std::runtime_error("hole loop references an invalid row");
            }
            hole.push_back(value);
        }
        holes.push_back(std::move(hole));
    }
    return holes;
}

inline PyObject* py_pslg_segment_memberships(PyObject*, PyObject* args) {
    PyObject* points_object = nullptr;
    PyObject* segments_object = nullptr;
    double tolerance = 0.0;
    if (!PyArg_ParseTuple(args, "OOd", &points_object, &segments_object, &tolerance)) {
        return nullptr;
    }
    Buffer points_buffer;
    Buffer segments_buffer;
    if (!acquire_matrix(points_object, points_buffer, 2, true, "points") ||
        !acquire_matrix(segments_object, segments_buffer, 2, false, "segments")) {
        return nullptr;
    }
    std::vector<std::vector<std::pair<double, Index>>> memberships;
    std::string failure;
    Py_BEGIN_ALLOW_THREADS
    try {
        const auto points = load_points(points_buffer.view);
        segment_memberships(points, segments_buffer.view.shape[0],
            [&](Index r, int c) { return integer_at(segments_buffer.view, r, c); },
            tolerance, memberships);
    } catch (const std::exception& error) {
        failure = error.what();
    }
    Py_END_ALLOW_THREADS
    if (!failure.empty()) {
        PyErr_SetString(PyExc_RuntimeError, failure.c_str());
        return nullptr;
    }
    PyObject* result = PyList_New(static_cast<Py_ssize_t>(memberships.size()));
    if (result == nullptr) {
        return nullptr;
    }
    for (Py_ssize_t number = 0; number < static_cast<Py_ssize_t>(memberships.size()); ++number) {
        const auto& rows = memberships[static_cast<std::size_t>(number)];
        PyObject* item = PyList_New(static_cast<Py_ssize_t>(rows.size()));
        if (item == nullptr) {
            Py_DECREF(result);
            return nullptr;
        }
        for (Py_ssize_t index = 0; index < static_cast<Py_ssize_t>(rows.size()); ++index) {
            PyList_SET_ITEM(
                item,
                index,
                PyLong_FromLongLong(rows[static_cast<std::size_t>(index)].second));
        }
        PyList_SET_ITEM(result, number, item);
    }
    return result;
}

inline PyObject* py_pslg_domain_classification(PyObject*, PyObject* args) {
    PyObject* points_object = nullptr;
    PyObject* outer_object = nullptr;
    PyObject* hole_indices_object = nullptr;
    PyObject* hole_offsets_object = nullptr;
    double tolerance = 0.0;
    if (!PyArg_ParseTuple(
            args,
            "OOOOd",
            &points_object,
            &outer_object,
            &hole_indices_object,
            &hole_offsets_object,
            &tolerance)) {
        return nullptr;
    }
    Buffer points_buffer;
    Buffer outer_buffer;
    Buffer hole_indices_buffer;
    Buffer hole_offsets_buffer;
    if (!acquire_matrix(points_object, points_buffer, 2, true, "points") ||
        !acquire_vector(outer_object, outer_buffer, "outer") ||
        !acquire_vector(hole_indices_object, hole_indices_buffer, "hole_indices") ||
        !acquire_vector(hole_offsets_object, hole_offsets_buffer, "hole_offsets")) {
        return nullptr;
    }
    std::vector<std::array<unsigned char, 3>> classified;
    std::string failure;
    Py_BEGIN_ALLOW_THREADS
    try {
        const auto points = load_points(points_buffer.view);
        const auto outer = load_vector(
            outer_buffer.view, static_cast<Index>(points.size()), "outer");
        const auto holes = load_holes(
            hole_indices_buffer.view,
            hole_offsets_buffer.view,
            static_cast<Index>(points.size()));
        classify_domain(points, outer, holes, tolerance, classified);
    } catch (const std::exception& error) {
        failure = error.what();
    }
    Py_END_ALLOW_THREADS
    if (!failure.empty()) {
        PyErr_SetString(PyExc_RuntimeError, failure.c_str());
        return nullptr;
    }
    PyObject* result = PyList_New(static_cast<Py_ssize_t>(classified.size()));
    if (result == nullptr) {
        return nullptr;
    }
    for (Py_ssize_t row = 0; row < static_cast<Py_ssize_t>(classified.size()); ++row) {
        const auto& value = classified[static_cast<std::size_t>(row)];
        PyObject* item = Py_BuildValue("(OOO)",
            value[0] ? Py_True : Py_False,
            value[1] ? Py_True : Py_False,
            value[2] ? Py_True : Py_False);
        if (item == nullptr) {
            Py_DECREF(result);
            return nullptr;
        }
        PyList_SET_ITEM(result, row, item);
    }
    return result;
}

inline std::set<ValidationEdge> load_edge_set(
    const Py_buffer& view,
    Index point_count,
    const char* name) {
    std::set<ValidationEdge> result;
    for (Py_ssize_t row = 0; row < view.shape[0]; ++row) {
        const Index first = integer_at(view, row, 0);
        const Index second = integer_at(view, row, 1);
        if (first < 0 || second < 0 || first >= point_count || second >= point_count ||
            first == second) {
            throw std::runtime_error(std::string(name) + " references an invalid row");
        }
        result.emplace(first, second);
    }
    return result;
}

inline PyObject* py_validate_triangulation(PyObject*, PyObject* args) {
    PyObject* points_object = nullptr;
    PyObject* triangles_object = nullptr;
    PyObject* segments_object = nullptr;
    PyObject* boundary_object = nullptr;
    PyObject* mandatory_object = nullptr;
    PyObject* outer_object = nullptr;
    PyObject* hole_indices_object = nullptr;
    PyObject* hole_offsets_object = nullptr;
    double tolerance = 0.0;
    if (!PyArg_ParseTuple(
            args,
            "OOOOOOOOd",
            &points_object,
            &triangles_object,
            &segments_object,
            &boundary_object,
            &mandatory_object,
            &outer_object,
            &hole_indices_object,
            &hole_offsets_object,
            &tolerance)) {
        return nullptr;
    }
    Buffer points_buffer;
    Buffer triangles_buffer;
    Buffer segments_buffer;
    Buffer boundary_buffer;
    Buffer mandatory_buffer;
    Buffer outer_buffer;
    Buffer hole_indices_buffer;
    Buffer hole_offsets_buffer;
    if (!acquire_matrix(points_object, points_buffer, 2, true, "points") ||
        !acquire_matrix(triangles_object, triangles_buffer, 3, false, "triangles") ||
        !acquire_matrix(segments_object, segments_buffer, 2, false, "segments") ||
        !acquire_matrix(boundary_object, boundary_buffer, 2, false, "boundary") ||
        !acquire_matrix(mandatory_object, mandatory_buffer, 2, false, "mandatory") ||
        !acquire_vector(outer_object, outer_buffer, "outer") ||
        !acquire_vector(hole_indices_object, hole_indices_buffer, "hole_indices") ||
        !acquire_vector(hole_offsets_object, hole_offsets_buffer, "hole_offsets")) {
        return nullptr;
    }
    std::vector<std::array<Index, 3>> canonical;
    std::string failure;
    bool interrupted = false;
    try {
        QualitySignalAwareGilRelease gil;
        const auto points = load_points(points_buffer.view);
        const Index point_count = static_cast<Index>(points.size());
        const auto outer = load_vector(outer_buffer.view, point_count, "outer");
        const auto holes = load_holes(
            hole_indices_buffer.view, hole_offsets_buffer.view, point_count);
        const auto required = load_edge_set(segments_buffer.view, point_count, "segments");
        const auto boundary = load_edge_set(boundary_buffer.view, point_count, "boundary");
        const auto mandatory = load_edge_set(mandatory_buffer.view, point_count, "mandatory");
        validate_triangulation(points, outer, holes, required, boundary, mandatory,
            triangles_buffer.view.shape[0],
            [&](Index r, int c) { return integer_at(triangles_buffer.view, r, c); },
            tolerance, [&] { return gil.interrupted(); }, canonical);
    } catch (const QualitySignalInterrupted&) {
        interrupted = true;
    } catch (const std::exception& error) {
        failure = error.what();
    }
    if (interrupted) return nullptr;
    if (!failure.empty()) {
        PyErr_SetString(PyExc_RuntimeError, failure.c_str());
        return nullptr;
    }
    PyObject* result = PyList_New(static_cast<Py_ssize_t>(canonical.size()));
    if (result == nullptr) {
        return nullptr;
    }
    for (Py_ssize_t row = 0; row < static_cast<Py_ssize_t>(canonical.size()); ++row) {
        const auto& triangle = canonical[static_cast<std::size_t>(row)];
        PyObject* item = Py_BuildValue("(LLL)",
            static_cast<long long>(triangle[0]),
            static_cast<long long>(triangle[1]),
            static_cast<long long>(triangle[2]));
        if (item == nullptr) {
            Py_DECREF(result);
            return nullptr;
        }
        PyList_SET_ITEM(result, row, item);
    }
    return result;
}

inline PyObject* py_recombine_decisions(PyObject*, PyObject* args) {
    if (PyTuple_Size(args) != 14) {
        PyErr_SetString(PyExc_TypeError, "recombine_decisions expects 14 arguments");
        return nullptr;
    }
    PyObject* objects[8]{};
    for (int index = 0; index < 8; ++index) {
        objects[index] = PyTuple_GetItem(args, index);
    }
    const double min_jacobian = PyFloat_AsDouble(PyTuple_GetItem(args, 8));
    const double max_aspect = PyFloat_AsDouble(PyTuple_GetItem(args, 9));
    const double min_angle = PyFloat_AsDouble(PyTuple_GetItem(args, 10));
    const double max_angle = PyFloat_AsDouble(PyTuple_GetItem(args, 11));
    const double max_warpage = PyFloat_AsDouble(PyTuple_GetItem(args, 12));
    const long long max_exchange_work = PyLong_AsLongLong(PyTuple_GetItem(args, 13));
    if (PyErr_Occurred()) {
        return nullptr;
    }
    Buffer points_buffer;
    Buffer triangles_buffer;
    Buffer triangle_ids_buffer;
    Buffer node_ids_buffer;
    Buffer active_rows_buffer;
    Buffer protected_buffer;
    Buffer unused_first;
    Buffer unused_second;
    if (!acquire_matrix(objects[0], points_buffer, 3, true, "points") ||
        !acquire_matrix(objects[1], triangles_buffer, 3, false, "triangles") ||
        !acquire_vector(objects[2], triangle_ids_buffer, "triangle_ids") ||
        !acquire_vector(objects[3], node_ids_buffer, "node_ids") ||
        !acquire_vector(objects[4], active_rows_buffer, "active_rows") ||
        !acquire_matrix(objects[5], protected_buffer, 2, false, "protected_edges")) {
        return nullptr;
    }
    // Arguments 6 and 7 are reserved for deterministic ABI growth.  They are
    // required empty int64 vectors so a future kernel can add ownership data
    // without changing the positional protocol.
    if (!acquire_vector(objects[6], unused_first, "reserved_first") ||
        !acquire_vector(objects[7], unused_second, "reserved_second") ||
        unused_first.view.shape[0] != 0 || unused_second.view.shape[0] != 0) {
        PyErr_SetString(PyExc_TypeError, "reserved recombination vectors must be empty");
        return nullptr;
    }

    std::vector<RecombineCandidate> selected;
    Index candidate_count = 0;
    Index rejected = 0;
    Index exchange_count = 0;
    Index exchange_work = 0;
    bool exchange_truncated = false;
    std::string failure;
    Py_BEGIN_ALLOW_THREADS
    try {
        const Index point_count = points_buffer.view.shape[0];
        const Index triangle_count = triangles_buffer.view.shape[0];
        if (triangle_ids_buffer.view.shape[0] != triangle_count ||
            node_ids_buffer.view.shape[0] != point_count) {
            throw std::runtime_error("recombination identity arrays disagree");
        }
        std::vector<Point3> points;
        points.reserve(static_cast<std::size_t>(point_count));
        for (Index row = 0; row < point_count; ++row) {
            points.push_back({
                floating_at(points_buffer.view, row, 0),
                floating_at(points_buffer.view, row, 1),
                floating_at(points_buffer.view, row, 2),
            });
        }
        std::vector<std::array<Index, 3>> triangles;
        triangles.reserve(static_cast<std::size_t>(triangle_count));
        for (Index row = 0; row < triangle_count; ++row) {
            triangles.push_back({
                integer_at(triangles_buffer.view, row, 0),
                integer_at(triangles_buffer.view, row, 1),
                integer_at(triangles_buffer.view, row, 2),
            });
        }
        std::set<RecombineEdge> protected_edges;
        for (Py_ssize_t row = 0; row < protected_buffer.view.shape[0]; ++row) {
            protected_edges.emplace(
                integer_at(protected_buffer.view, row, 0),
                integer_at(protected_buffer.view, row, 1));
        }
        recombine_decisions(points, triangles, protected_edges, active_rows_buffer.view.shape[0],
            [&](Index r) { return integer_at(active_rows_buffer.view, r); },
            [&](Index r) { return integer_at(node_ids_buffer.view, r); },
            [&](Index r) { return integer_at(triangle_ids_buffer.view, r); },
            min_jacobian, max_aspect, min_angle, max_angle, max_warpage, max_exchange_work,
            selected, candidate_count, rejected, exchange_count, exchange_work, exchange_truncated);
    } catch (const std::exception& error) {
        failure = error.what();
    }
    Py_END_ALLOW_THREADS
    if (!failure.empty()) {
        PyErr_SetString(PyExc_RuntimeError, failure.c_str());
        return nullptr;
    }
    PyObject* rows = PyList_New(static_cast<Py_ssize_t>(selected.size()));
    if (rows == nullptr) {
        return nullptr;
    }
    for (Py_ssize_t row = 0; row < static_cast<Py_ssize_t>(selected.size()); ++row) {
        const auto& value = selected[static_cast<std::size_t>(row)];
        PyObject* item = Py_BuildValue(
            "(LLLLLLLLddddddd)",
            static_cast<long long>(value.first),
            static_cast<long long>(value.second),
            static_cast<long long>(value.shared.first),
            static_cast<long long>(value.shared.second),
            static_cast<long long>(value.corners[0]),
            static_cast<long long>(value.corners[1]),
            static_cast<long long>(value.corners[2]),
            static_cast<long long>(value.corners[3]),
            value.score,
            value.metrics.area,
            value.metrics.aspect,
            value.metrics.minimum_angle,
            value.metrics.maximum_angle,
            value.metrics.jacobian,
            value.metrics.warpage);
        if (item == nullptr) {
            Py_DECREF(rows);
            return nullptr;
        }
        PyList_SET_ITEM(rows, row, item);
    }
    return Py_BuildValue(
        "{s:N,s:L,s:L,s:L,s:L,s:O}",
        "selected", rows,
        "candidate_count", static_cast<long long>(candidate_count),
        "rejected_candidate_count", static_cast<long long>(rejected),
        "exchange_count", static_cast<long long>(exchange_count),
        "exchange_work", static_cast<long long>(exchange_work),
        "exchange_truncated", exchange_truncated ? Py_True : Py_False);
}

inline PyObject* py_element_quality(PyObject*, PyObject* args) {
    PyObject* points_object = nullptr;
    PyObject* cells_object = nullptr;
    int corners = 0;
    if (!PyArg_ParseTuple(args, "OOi", &points_object, &cells_object, &corners)) {
        return nullptr;
    }
    if (corners != 3 && corners != 4) {
        PyErr_SetString(PyExc_ValueError, "element quality needs three or four corners");
        return nullptr;
    }
    Buffer points_buffer;
    Buffer cells_buffer;
    if (!acquire_matrix(points_object, points_buffer, 3, true, "points") ||
        !acquire_matrix(cells_object, cells_buffer, corners, false, "cells")) {
        return nullptr;
    }
    std::vector<QuadMetrics> values;
    std::string failure;
    Py_BEGIN_ALLOW_THREADS
    try {
        std::vector<Point3> points;
        points.reserve(static_cast<std::size_t>(points_buffer.view.shape[0]));
        for (Py_ssize_t row = 0; row < points_buffer.view.shape[0]; ++row) {
            points.push_back({
                floating_at(points_buffer.view, row, 0),
                floating_at(points_buffer.view, row, 1),
                floating_at(points_buffer.view, row, 2),
            });
        }
        element_quality(points, cells_buffer.view.shape[0],
            [&](Index r, int c) { return integer_at(cells_buffer.view, r, c); }, corners, values);
    } catch (const std::exception& error) {
        failure = error.what();
    }
    Py_END_ALLOW_THREADS
    if (!failure.empty()) {
        PyErr_SetString(PyExc_RuntimeError, failure.c_str());
        return nullptr;
    }
    PyObject* result = PyList_New(static_cast<Py_ssize_t>(values.size()));
    if (result == nullptr) {
        return nullptr;
    }
    for (Py_ssize_t row = 0; row < static_cast<Py_ssize_t>(values.size()); ++row) {
        const auto& value = values[static_cast<std::size_t>(row)];
        PyObject* item = Py_BuildValue(
            "(dddddd)",
            value.area,
            value.aspect,
            value.minimum_angle,
            value.maximum_angle,
            value.jacobian,
            value.warpage);
        if (item == nullptr) {
            Py_DECREF(result);
            return nullptr;
        }
        PyList_SET_ITEM(result, row, item);
    }
    return result;
}

}  // namespace anymesher_quality_native
