#pragma once

#include "_triangulation_native.hpp"
#include <anymesher/ghost_seed.hpp>

namespace anymesher_native {

inline PyObject* py_ghost_delaunay(PyObject*, PyObject* args) {
    PyObject *points_object = nullptr, *callback = Py_None;
    if (!PyArg_ParseTuple(args, "O|O:ghost_delaunay", &points_object, &callback)) return nullptr;
    if (callback != Py_None && !PyCallable_Check(callback)) {
        PyErr_SetString(PyExc_TypeError, "cancellation must be callable");
        return nullptr;
    }
    Buffer buffer;
    if (!acquire_float64_matrix(points_object, buffer, "points")) return nullptr;
    std::vector<Point> points;
    try {
        points.reserve(static_cast<std::size_t>(buffer.view.shape[0]));
        for (Py_ssize_t row = 0; row < buffer.view.shape[0]; ++row) {
            const Point p{float64_at(buffer.view, row, 0), float64_at(buffer.view, row, 1)};
            for (double v : {p.x, p.y}) {
                if (!std::isfinite(v) || std::abs(v) > std::ldexp(1.0, 64) ||
                    (v != 0.0 && std::abs(v) < std::ldexp(1.0, -64))) {
                    PyErr_SetString(PyExc_ValueError, "ghost seed coordinate range is unsupported");
                    return nullptr;
                }
            }
            points.push_back(p);
        }
    } catch (const std::bad_alloc&) { return PyErr_NoMemory(); }
    PyThreadState* released_state = PyEval_SaveThread();
    CallbackContext context{callback, &released_state, false, nullptr, nullptr};
    std::vector<std::array<Index, 3>> triangles;
    if (!round_to_nearest()) {
        PyEval_RestoreThread(released_state);
        return Py_BuildValue("(ss)", "rounding_mode", "rounding mode is not round-to-nearest");
    }
    try {
        GhostSeed engine(std::move(points), invoke_callback, &context);
        triangles = engine.run();
    } catch (const CallbackFailure&) {
        PyEval_RestoreThread(released_state);
        return nullptr;
    } catch (const GhostRefusal& refusal) {
        // Refusals are returned, not raised: (code, message).
        PyEval_RestoreThread(released_state);
        return Py_BuildValue("(ss)", refusal.code, refusal.what());
    } catch (const std::bad_alloc&) {
        PyEval_RestoreThread(released_state);
        return PyErr_NoMemory();
    } catch (const std::exception& error) {
        PyEval_RestoreThread(released_state);
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }
    PyEval_RestoreThread(released_state);
    PyObject* result = PyList_New(static_cast<Py_ssize_t>(triangles.size()));
    if (result == nullptr) return nullptr;
    for (std::size_t row = 0; row < triangles.size(); ++row) {
        const auto& t = triangles[row];
        PyObject* value = Py_BuildValue("(LLL)", static_cast<long long>(t[0]),
                                        static_cast<long long>(t[1]), static_cast<long long>(t[2]));
        if (value == nullptr) { Py_DECREF(result); return nullptr; }
        PyList_SET_ITEM(result, static_cast<Py_ssize_t>(row), value);
    }
    return result;
}

}  // namespace anymesher_native
