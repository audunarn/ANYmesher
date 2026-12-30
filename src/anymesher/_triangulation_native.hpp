#pragma once

#include <Python.h>

#include "_native_buffer.hpp"

#include <anymesher/triangulation.hpp>

namespace anymesher_native {

struct Buffer {
    Py_buffer view{};
    bool acquired = false;

    ~Buffer() {
        if (acquired) {
            PyBuffer_Release(&view);
        }
    }
};

inline bool native_format(const char* format, const char* code) {
    return format != nullptr &&
           (std::strcmp(format, code) == 0 ||
            (format[0] == '@' && std::strcmp(format + 1, code) == 0) ||
            (format[0] == '=' && std::strcmp(format + 1, code) == 0));
}

inline bool acquire_float64_matrix(PyObject* object, Buffer& buffer, const char* name) {
    if (PyObject_GetBuffer(
            object, &buffer.view, PyBUF_FORMAT | PyBUF_ND | PyBUF_STRIDES) < 0) {
        return false;
    }
    buffer.acquired = true;
    if (buffer.view.ndim != 2 || buffer.view.shape == nullptr ||
        buffer.view.shape[1] != 2 || buffer.view.itemsize != 8 ||
        !native_format(buffer.view.format, "d") ||
        !PyBuffer_IsContiguous(&buffer.view, 'C')) {
        PyErr_Format(PyExc_TypeError,
                     "%s must be a C-contiguous native float64 matrix with two columns",
                     name);
        return false;
    }
    return true;
}

inline bool acquire_int64_matrix(PyObject* object, Buffer& buffer, const char* name) {
    if (PyObject_GetBuffer(
            object, &buffer.view, PyBUF_FORMAT | PyBUF_ND | PyBUF_STRIDES) < 0) {
        return false;
    }
    buffer.acquired = true;
    if (buffer.view.ndim != 2 || buffer.view.shape == nullptr ||
        buffer.view.shape[1] != 2 || buffer.view.itemsize != 8 ||
        !(native_format(buffer.view.format, "q") ||
          native_format(buffer.view.format, "l")) ||
        !PyBuffer_IsContiguous(&buffer.view, 'C')) {
        PyErr_Format(PyExc_TypeError,
                     "%s must be a C-contiguous native signed-int64 matrix with two columns",
                     name);
        return false;
    }
    return true;
}

inline bool acquire_int64_vector(PyObject* object, Buffer& buffer, const char* name) {
    if (PyObject_GetBuffer(
            object, &buffer.view, PyBUF_FORMAT | PyBUF_ND | PyBUF_STRIDES) < 0) {
        return false;
    }
    buffer.acquired = true;
    if (buffer.view.ndim != 1 || buffer.view.shape == nullptr ||
        buffer.view.itemsize != 8 ||
        !(native_format(buffer.view.format, "q") ||
          native_format(buffer.view.format, "l")) ||
        !PyBuffer_IsContiguous(&buffer.view, 'C')) {
        PyErr_Format(PyExc_TypeError,
                     "%s must be a C-contiguous native signed-int64 vector",
                     name);
        return false;
    }
    return true;
}

inline double float64_at(const Py_buffer& view, Py_ssize_t row, Py_ssize_t column) {
    return anymesher_buffer::scalar_at<double>(view, row, column);
}

inline Index int64_at(const Py_buffer& view, Py_ssize_t row, Py_ssize_t column = 0) {
    return anymesher_buffer::scalar_at<Index>(view, row, column);
}

struct CallbackContext {
    PyObject* callback = nullptr;
    PyThreadState** released_state = nullptr;
    bool failed = false;
    PyObject* orientation = nullptr;
    PyObject* circle = nullptr;
};

struct CallbackFailure {};

inline void invoke_callback(void* raw, const char* phase) {
    auto* context = static_cast<CallbackContext*>(raw);
    if (context == nullptr || context->callback == nullptr ||
        context->callback == Py_None) {
        return;
    }
    PyEval_RestoreThread(*context->released_state);
    *context->released_state = nullptr;
    PyObject* result = PyObject_CallFunction(context->callback, "s", phase);
    if (result == nullptr) {
        context->failed = true;
    } else {
        Py_DECREF(result);
    }
    *context->released_state = PyEval_SaveThread();
    if (context->failed) {
        throw CallbackFailure{};
    }
}

inline double invoke_reference_predicate(
    void* raw, const Point& a, const Point& b, const Point& c,
    const Point* p, bool circle) {
    auto* context = static_cast<CallbackContext*>(raw);
    PyEval_RestoreThread(*context->released_state);
    *context->released_state = nullptr;
    PyObject* result = circle
        ? PyObject_CallFunction(context->circle, "(dd)(dd)(dd)(dd)",
                                a.x,a.y,b.x,b.y,c.x,c.y,p->x,p->y)
        : PyObject_CallFunction(context->orientation, "(dd)(dd)(dd)",
                                a.x,a.y,b.x,b.y,c.x,c.y);
    double value = 0.0;
    if (result == nullptr) {
        context->failed = true;
    } else {
        value = PyFloat_AsDouble(result);
        Py_DECREF(result);
        context->failed = PyErr_Occurred() != nullptr;
    }
    *context->released_state = PyEval_SaveThread();
    if (context->failed) throw CallbackFailure{};
    if (!circle) {
        // Decimal(prec=80) is the reference contract.  If it disagrees with
        // exact geometry, connectivity of the native cavity is not proven;
        // let Python perform its complete reference scan instead.
        const int exact = expansion_sign(exact_orient_expansion(a,b,c));
        const int reference = (value>0.0)-(value<0.0);
        if (reference != exact)
            throw std::runtime_error("reference orientation requires full-scan fallback");
    }
    return value;
}

inline PyObject* py_reference_delaunay(PyObject*, PyObject* args) {
    PyObject *points_object=nullptr, *orientation=nullptr, *circle=nullptr, *callback=Py_None;
    if (!PyArg_ParseTuple(args, "OOO|O:reference_delaunay",
                          &points_object, &orientation, &circle, &callback)) return nullptr;
    if (!PyCallable_Check(orientation) || !PyCallable_Check(circle) ||
        (callback!=Py_None && !PyCallable_Check(callback))) {
        PyErr_SetString(PyExc_TypeError, "reference predicates and cancellation must be callable");
        return nullptr;
    }
    Buffer buffer;
    if (!acquire_float64_matrix(points_object, buffer, "points")) return nullptr;
    if (buffer.view.shape[0]<3) {
        PyErr_SetString(PyExc_ValueError, "reference insertion needs at least three points");
        return nullptr;
    }
    std::vector<Point> points;
    try {
        points.reserve(static_cast<std::size_t>(buffer.view.shape[0]));
        for (Py_ssize_t row=0;row<buffer.view.shape[0];++row) {
            const Point p{float64_at(buffer.view,row,0),float64_at(buffer.view,row,1)};
            for (double v:{p.x,p.y}) {
                if (!std::isfinite(v) || std::abs(v)>std::ldexp(1.0,64) ||
                    (v!=0.0 && std::abs(v)<std::ldexp(1.0,-64))) {
                    PyErr_SetString(PyExc_ValueError, "reference insertion coordinate range is unsupported");
                    return nullptr;
                }
            }
            points.push_back(p);
        }
    } catch (const std::bad_alloc&) { return PyErr_NoMemory(); }
    PyThreadState* released_state=PyEval_SaveThread();
    CallbackContext context{callback,&released_state,false,orientation,circle};
    std::vector<std::array<Index,3>> triangles;
    try {
        Triangulator engine(std::move(points), {}, {}, {}, invoke_callback, &context,
                            invoke_reference_predicate);
        triangles=engine.run_reference_seed();
    } catch (const CallbackFailure&) {
        PyEval_RestoreThread(released_state);
        return nullptr;
    } catch (const std::bad_alloc&) {
        PyEval_RestoreThread(released_state);
        return PyErr_NoMemory();
    } catch (const std::exception& error) {
        PyEval_RestoreThread(released_state);
        PyErr_SetString(PyExc_RuntimeError,error.what());
        return nullptr;
    }
    PyEval_RestoreThread(released_state);
    PyObject* result=PyList_New(static_cast<Py_ssize_t>(triangles.size()));
    if (result==nullptr) return nullptr;
    for (std::size_t row=0;row<triangles.size();++row) {
        const auto& triangle=triangles[row];
        PyObject* value=Py_BuildValue("(LLL)",static_cast<long long>(triangle[0]),
                                     static_cast<long long>(triangle[1]),
                                     static_cast<long long>(triangle[2]));
        if (value==nullptr) { Py_DECREF(result); return nullptr; }
        PyList_SET_ITEM(result,static_cast<Py_ssize_t>(row),value);
    }
    return result;
}

inline PyObject* py_constrained_triangulate(PyObject*, PyObject* args) {
    PyObject* points_object = nullptr;
    PyObject* segments_object = nullptr;
    PyObject* outer_object = nullptr;
    PyObject* hole_indices_object = nullptr;
    PyObject* hole_offsets_object = nullptr;
    PyObject* callback = Py_None;
    if (!PyArg_ParseTuple(
            args,
            "OOOOO|O:constrained_triangulate",
            &points_object,
            &segments_object,
            &outer_object,
            &hole_indices_object,
            &hole_offsets_object,
            &callback)) {
        return nullptr;
    }
    if (callback != Py_None && !PyCallable_Check(callback)) {
        PyErr_SetString(PyExc_TypeError, "cancellation_check must be callable or None");
        return nullptr;
    }

    Buffer points_buffer;
    Buffer segments_buffer;
    Buffer outer_buffer;
    Buffer hole_indices_buffer;
    Buffer hole_offsets_buffer;
    if (!acquire_float64_matrix(points_object, points_buffer, "points") ||
        !acquire_int64_matrix(segments_object, segments_buffer, "segments") ||
        !acquire_int64_vector(outer_object, outer_buffer, "outer_loop") ||
        !acquire_int64_vector(
            hole_indices_object, hole_indices_buffer, "hole_indices") ||
        !acquire_int64_vector(
            hole_offsets_object, hole_offsets_buffer, "hole_offsets")) {
        return nullptr;
    }
    const Py_ssize_t point_count = points_buffer.view.shape[0];
    if (point_count < 3 || outer_buffer.view.shape[0] < 3) {
        PyErr_SetString(PyExc_ValueError,
                        "compiled triangulation requires at least three points and outer rows");
        return nullptr;
    }

    std::vector<Point> points;
    std::vector<Edge> segments;
    std::vector<Index> outer;
    std::vector<std::vector<Index>> holes;
    try {
        points.reserve(static_cast<std::size_t>(point_count));
        for (Py_ssize_t row = 0; row < point_count; ++row) {
            const Point point{float64_at(points_buffer.view, row, 0),
                              float64_at(points_buffer.view, row, 1)};
            if (!std::isfinite(point.x) || !std::isfinite(point.y)) {
                throw std::runtime_error("compiled triangulation points must be finite");
            }
            // The exact predicate range (anymesher._coordinate_range).
            for (const double value : {point.x, point.y}) {
                if (value != 0.0 && (std::abs(value) > std::ldexp(1.0, 200) ||
                                     std::abs(value) < std::ldexp(1.0, -200))) {
                    throw std::runtime_error(
                        "coordinate outside the exact predicate range");
                }
            }
            points.push_back(point);
        }
        segments.reserve(static_cast<std::size_t>(segments_buffer.view.shape[0]));
        for (Py_ssize_t row = 0; row < segments_buffer.view.shape[0]; ++row) {
            const Index first = int64_at(segments_buffer.view, row, 0);
            const Index second = int64_at(segments_buffer.view, row, 1);
            if (first < 0 || second < 0 || first >= point_count ||
                second >= point_count || first == second) {
                throw std::runtime_error("compiled triangulation received an invalid segment");
            }
            segments.emplace_back(first, second);
        }
        outer.reserve(static_cast<std::size_t>(outer_buffer.view.shape[0]));
        for (Py_ssize_t row = 0; row < outer_buffer.view.shape[0]; ++row) {
            const Index value = int64_at(outer_buffer.view, row);
            if (value < 0 || value >= point_count) {
                throw std::runtime_error("compiled triangulation outer loop is out of range");
            }
            outer.push_back(value);
        }
        const Py_ssize_t offset_count = hole_offsets_buffer.view.shape[0];
        if (offset_count < 1 || int64_at(hole_offsets_buffer.view, 0) != 0 ||
            int64_at(hole_offsets_buffer.view, offset_count - 1) !=
                hole_indices_buffer.view.shape[0]) {
            throw std::runtime_error("compiled triangulation hole offsets are invalid");
        }
        for (Py_ssize_t number = 0; number + 1 < offset_count; ++number) {
            const Index start = int64_at(hole_offsets_buffer.view, number);
            const Index end = int64_at(hole_offsets_buffer.view, number + 1);
            if (start < 0 || end < start || end > hole_indices_buffer.view.shape[0] ||
                end - start < 3) {
                throw std::runtime_error("compiled triangulation hole offsets are invalid");
            }
            std::vector<Index> hole;
            hole.reserve(static_cast<std::size_t>(end - start));
            for (Index row = start; row < end; ++row) {
                const Index value = int64_at(hole_indices_buffer.view, row);
                if (value < 0 || value >= point_count) {
                    throw std::runtime_error("compiled triangulation hole loop is out of range");
                }
                hole.push_back(value);
            }
            holes.push_back(std::move(hole));
        }
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    } catch (const std::exception& error) {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }

    PyThreadState* released_state = PyEval_SaveThread();
    CallbackContext callback_context{callback, &released_state, false};
    std::vector<std::array<Index, 3>> triangles;
    double insertion_seconds = 0.0;
    double recovery_seconds = 0.0;
    double filter_seconds = 0.0;
    std::size_t workspace_bytes = 0;
    try {
        Triangulator triangulator(
            std::move(points),
            std::move(segments),
            std::move(outer),
            std::move(holes),
            invoke_callback,
            &callback_context);
        triangles = triangulator.run();
        insertion_seconds = triangulator.insertion_seconds();
        recovery_seconds = triangulator.recovery_seconds();
        filter_seconds = triangulator.filter_seconds();
        workspace_bytes = triangulator.workspace_bytes();
    } catch (const CallbackFailure&) {
        PyEval_RestoreThread(released_state);
        return nullptr;
    } catch (const std::bad_alloc&) {
        PyEval_RestoreThread(released_state);
        return PyErr_NoMemory();
    } catch (const std::exception& error) {
        PyEval_RestoreThread(released_state);
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }
    PyEval_RestoreThread(released_state);

    PyObject* triangle_list = PyList_New(static_cast<Py_ssize_t>(triangles.size()));
    if (triangle_list == nullptr) {
        return nullptr;
    }
    for (Py_ssize_t row = 0; row < static_cast<Py_ssize_t>(triangles.size()); ++row) {
        const auto& triangle = triangles[static_cast<std::size_t>(row)];
        PyObject* value = Py_BuildValue(
            "(LLL)",
            static_cast<long long>(triangle[0]),
            static_cast<long long>(triangle[1]),
            static_cast<long long>(triangle[2]));
        if (value == nullptr) {
            Py_DECREF(triangle_list);
            return nullptr;
        }
        PyList_SET_ITEM(triangle_list, row, value);
    }
    PyObject* diagnostics = Py_BuildValue(
        "{s:d,s:d,s:d,s:K}",
        "insertion_seconds", insertion_seconds,
        "segment_recovery_seconds", recovery_seconds,
        "domain_filter_seconds", filter_seconds,
        "workspace_bytes", static_cast<unsigned long long>(workspace_bytes));
    if (diagnostics == nullptr) {
        Py_DECREF(triangle_list);
        return nullptr;
    }
    return Py_BuildValue("NN", triangle_list, diagnostics);
}

}  // namespace anymesher_native
