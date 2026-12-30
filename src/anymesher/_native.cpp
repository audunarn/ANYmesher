#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include "_native_buffer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <new>
#include <utility>
#include <vector>

#include <anymesher/mapped.hpp>
#include <anymesher/topology.hpp>
#include "_triangulation_native.hpp"
#include "_exact_probe_native.hpp"
#include "_ghost_seed_native.hpp"
#include "_quality_pipeline_native.hpp"
#include "_native_v2.hpp"
#include "_finite_hull_native.hpp"

namespace {

bool is_float64(const Py_buffer& view) {
    return view.itemsize == static_cast<Py_ssize_t>(sizeof(double)) &&
           view.format != nullptr &&
           (view.format[0] == 'd' ||
            ((view.format[0] == '=' || view.format[0] == '@') &&
             view.format[1] == 'd'));
}

using anymesher_buffer::integer_at;
using anymesher_buffer::is_integer;

bool acquire_matrix(
    PyObject* object,
    Py_buffer& view,
    Py_ssize_t columns,
    bool floating,
    const char* name) {
    if (PyObject_GetBuffer(object, &view, PyBUF_FORMAT | PyBUF_ND | PyBUF_STRIDES) < 0) {
        return false;
    }
    const bool valid_shape = view.ndim == 2 && view.shape != nullptr &&
                             view.shape[1] == columns && view.strides != nullptr;
    const bool valid_type = floating ? is_float64(view) : is_integer(view);
    if (!valid_shape || !valid_type) {
        PyBuffer_Release(&view);
        PyErr_Format(
            PyExc_TypeError,
            "%s must be a two-dimensional %s buffer with %zd columns",
            name,
            floating ? "float64" : "integer",
            columns);
        return false;
    }
    return true;
}

struct TriangleReader {
    const Py_buffer& rows;

    anymesher::Triangle operator()(std::size_t index) const {
        const auto row = static_cast<Py_ssize_t>(index);
        return {integer_at(rows, row, 0), integer_at(rows, row, 1), integer_at(rows, row, 2)};
    }
};

// The guard restores the GIL before exception translation. interrupted()
// leaves the GIL held on failure, with the original host exception set.
template<class Work>
bool run_kernel(Work work, void (*reject)(const char*) = nullptr) {
    try {
        using Guard = anymesher_native_v2::SignalAwareGilRelease;
        Guard release;
        work(anymesher::Cancellation{
            [](void* context) { return static_cast<Guard*>(context)->interrupted(); },
            &release});
        return true;
    } catch (const anymesher::MeshError& error) {
        if (!PyErr_Occurred()) {
            if (reject) {
                reject(error.what());
            } else {
                PyErr_SetString(error.code == anymesher::ErrorCode::missing_node
                                    ? PyExc_IndexError : PyExc_ValueError, error.what());
            }
        }
    } catch (const std::bad_alloc&) {
        if (!PyErr_Occurred()) PyErr_NoMemory();
    } catch (const std::length_error& error) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_OverflowError, error.what());
    } catch (...) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "native mesh kernel failed");
    }
    return false;
}

PyObject* py_orient2d(PyObject*, PyObject* args) {
    double ax, ay, bx, by, cx, cy;
    if (!PyArg_ParseTuple(args, "dddddd:orient2d", &ax, &ay, &bx, &by, &cx, &cy)) {
        return nullptr;
    }
    return PyFloat_FromDouble(static_cast<double>(anymesher::orient2d_value(ax, ay, bx, by, cx, cy)));
}

PyObject* py_incircle(PyObject*, PyObject* args) {
    double ax, ay, bx, by, cx, cy, dx, dy;
    if (!PyArg_ParseTuple(
            args,
            "dddddddd:incircle",
            &ax,
            &ay,
            &bx,
            &by,
            &cx,
            &cy,
            &dx,
            &dy)) {
        return nullptr;
    }
    return PyFloat_FromDouble(
        static_cast<double>(anymesher::incircle_value(ax, ay, bx, by, cx, cy, dx, dy)));
}

PyObject* py_orient2d_many(PyObject*, PyObject* args) {
    PyObject* points_object = nullptr;
    PyObject* triangles_object = nullptr;
    if (!PyArg_ParseTuple(
            args,
            "OO:orient2d_many",
            &points_object,
            &triangles_object)) {
        return nullptr;
    }
    Py_buffer points{};
    Py_buffer triangles{};
    if (!acquire_matrix(points_object, points, 2, true, "points")) {
        return nullptr;
    }
    if (!acquire_matrix(triangles_object, triangles, 3, false, "triangles")) {
        PyBuffer_Release(&points);
        return nullptr;
    }

    const Py_ssize_t count = triangles.shape[0];
    std::vector<double> values;
    const bool ok = run_kernel([&](anymesher::Cancellation cancel) {
        auto point = [&](anymesher::Id id) {
            const auto row = static_cast<Py_ssize_t>(id);
            return std::array<double, 2>{
                anymesher_buffer::scalar_at<double>(points, row, 0),
                anymesher_buffer::scalar_at<double>(points, row, 1)};
        };
        values = anymesher::orient2d_many(
            points.shape[0], count, point, TriangleReader{triangles}, cancel);
    });
    PyBuffer_Release(&triangles);
    PyBuffer_Release(&points);
    if (!ok) return nullptr;
    PyObject* result = PyList_New(count);
    if (result == nullptr) {
        return nullptr;
    }
    for (Py_ssize_t index = 0; index < count; ++index) {
        PyObject* value = PyFloat_FromDouble(values[static_cast<std::size_t>(index)]);
        if (value == nullptr) {
            Py_DECREF(result);
            return nullptr;
        }
        PyList_SET_ITEM(result, index, value);
    }
    return result;
}

PyObject* py_triangle_adjacency(PyObject*, PyObject* object) {
    Py_buffer triangles{};
    if (!acquire_matrix(object, triangles, 3, false, "triangles")) {
        return nullptr;
    }
    anymesher::Adjacency incidence;
    const bool ok = run_kernel([&](anymesher::Cancellation cancel) {
        incidence = anymesher::triangle_adjacency(
            triangles.shape[0], TriangleReader{triangles}, cancel);
    });
    PyBuffer_Release(&triangles);
    if (!ok) return nullptr;
    if (incidence.size() > static_cast<std::size_t>(PY_SSIZE_T_MAX)) {
        PyErr_SetString(PyExc_OverflowError, "too many triangle edges");
        return nullptr;
    }
    PyObject* result = PyList_New(static_cast<Py_ssize_t>(incidence.size()));
    if (result == nullptr) {
        return nullptr;
    }
    Py_ssize_t output = 0;
    for (const auto& entry : incidence) {
        PyObject* tuple = Py_BuildValue(
            "(LLLL)",
            entry.first.first,
            entry.first.second,
            entry.second.left,
            entry.second.right);
        if (tuple == nullptr) {
            Py_DECREF(result);
            return nullptr;
        }
        PyList_SET_ITEM(result, output++, tuple);
    }
    return result;
}

#include "_mapped_native.hpp"

PyMethodDef methods[] = {
    {"mapped_demand", mapped_binding::demand, METH_VARARGS, "Accumulate sampled edge demand."},
    {"mapped_coons", mapped_binding::blend, METH_VARARGS, "Blend sampled mapped boundaries."},
    {"mapped_offsets", mapped_binding::offsets, METH_VARARGS, "Index a mapped cell batch."},
    {"mapped_quality", mapped_binding::quality, METH_VARARGS, "Report mapped corner metrics."},
    {"orient2d", py_orient2d, METH_VARARGS, "Robust long-double 2D orientation."},
    {"incircle", py_incircle, METH_VARARGS, "Robust long-double in-circle predicate."},
    {"orient2d_many", py_orient2d_many, METH_VARARGS, "Batch triangle orientations with the GIL released."},
    {"triangle_adjacency", py_triangle_adjacency, METH_O, "Deterministic edge incidence for triangle connectivity."},
    {"constrained_triangulate", anymesher_native::py_constrained_triangulate, METH_VARARGS,
     "Deterministic constrained triangulation over canonical prepared PSLG buffers."},
    {"reference_delaunay", anymesher_native::py_reference_delaunay, METH_VARARGS,
     "Reference-compatible insertion with adaptive Python predicate oracles."},
    {"exact_arithmetic_probe", anymesher_native::py_exact_arithmetic_probe, METH_VARARGS,
     "Error-free transform self-check (two_product, two_sum, split, exact orientation)."},
    {"ghost_delaunay", anymesher_native::py_ghost_delaunay, METH_VARARGS,
     "Complete Delaunay seed with a symbolic vertex at infinity (exact predicates)."},
    {"pslg_segment_memberships", anymesher_quality_native::py_pslg_segment_memberships, METH_VARARGS,
     "Batch deterministic point-on-segment memberships."},
    {"pslg_domain_classification", anymesher_quality_native::py_pslg_domain_classification, METH_VARARGS,
     "Batch deterministic PSLG domain classification."},
    {"validate_triangulation", anymesher_quality_native::py_validate_triangulation, METH_VARARGS,
     "Validate and canonicalize a compiled triangulation."},
    {"recombine_decisions", anymesher_quality_native::py_recombine_decisions, METH_VARARGS,
     "Select deterministic quality-qualified triangle pairs."},
    {"element_quality", anymesher_quality_native::py_element_quality, METH_VARARGS,
     "Evaluate triangle or quadrilateral quality in one native batch."},
    {"native_v2_metric_lengths", anymesher_native_v2::py_metric_lengths, METH_VARARGS,
     "Evaluate physical metric edge lengths with the GIL released."},
    {"native_v2_gradation_limit", anymesher_native_v2::py_gradation_limit, METH_VARARGS,
     "Apply deterministic scalar metric gradation limiting."},
    {"native_v2_gradation_limit_cancellable", anymesher_native_v2::py_gradation_limit, METH_VARARGS,
     "Limit metric gradation with bounded host cancellation checkpoints."},
    {"native_v2_t3_incidence", anymesher_native_v2::py_t3_incidence, METH_VARARGS,
     "Prepare an immutable persistent T3 incidence snapshot."},
    {"native_v2_t3_incidence_check", anymesher_native_v2::py_t3_incidence_check, METH_VARARGS,
     "Require exact connectivity binding for a T3 snapshot."},
    {"native_v2_mutable_t3_insert", anymesher_native_v2::py_mutable_t3_insert, METH_VARARGS,
     "Perform one atomic deterministic mutable-T3 cavity insertion."},
    {"native_v2_mutable_t3_insert_cancellable", anymesher_native_v2::py_mutable_t3_insert, METH_VARARGS,
     "Perform detached T3 insertion with bounded host cancellation checkpoints."},
    {"native_v2_local_edge_flip", anymesher_native_v2::py_local_edge_flip, METH_VARARGS,
     "Perform deterministic metric local-edge flips with the GIL released."},
    {"native_v2_constrained_smoothing", anymesher_native_v2::py_constrained_smoothing, METH_VARARGS,
     "Perform deterministic constrained smoothing with the GIL released."},
    {"finite_hull_seed", anymesher_fhs::py_finite_hull_seed, METH_VARARGS,
     "Decision-identical native finite-hull seed (fan, exact insertion, Lawson flips)."},
    {"fhs_orient_sign", anymesher_fhs::py_fhs_orient_sign, METH_VARARGS, "Sign of the exact orient2d (probe)."},
    {"fhs_incircle_sign", anymesher_fhs::py_fhs_incircle_sign, METH_VARARGS, "Sign of the exact incircle (probe)."},
    {"fhs_predicate_signs", anymesher_fhs::py_fhs_predicate_signs, METH_VARARGS,
     "Batch orient/incircle signs over rows of eight float64 values (probe)."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef module = {
    PyModuleDef_HEAD_INIT,
    "_native",
    "Small deterministic C++17 kernels for ANYmesher.",
    -1,
    methods,
};

}  // namespace

PyMODINIT_FUNC PyInit__native() {
    return PyModule_Create(&module);
}
