#pragma once

// Included in _native.cpp after run_kernel. Parse only immutable bytes under
// the GIL. The argument tuple owns the storage throughout the synchronous call.
namespace mapped_binding {

namespace core = anymesher::mapped;
using anymesher::Cancellation;
using anymesher::ErrorCode;
using anymesher::MeshError;

// Translate only C++ validation failures, after GIL restoration. Wrapping
// ValueError in Python would also catch exceptions raised by signal handlers.
inline void reject_input(const char* message) {
    PyObject* errors = PyImport_ImportModule("anymesher.errors");
    if (!errors) return;
    PyObject* type = PyObject_GetAttrString(errors, "MeshError");
    Py_DECREF(errors);
    if (!type) return;
    PyErr_SetString(type, message);
    Py_DECREF(type);
}

struct Doubles {
    const char* data;
    std::size_t bytes;

    explicit Doubles(PyObject* value)
        : data(PyBytes_AS_STRING(value)), bytes(static_cast<std::size_t>(PyBytes_GET_SIZE(value))) {}

    std::size_t count(std::size_t width) const {
        if (bytes % (width * sizeof(double))) {
            throw MeshError(ErrorCode::invalid_coordinate, "mis-sized mapped input");
        }
        return bytes / (width * sizeof(double));
    }

    double at(std::size_t index) const {
        const double x = anymesher_buffer::load<double>(data + index * sizeof(double));
        if (!std::isfinite(x)) {
            throw MeshError(ErrorCode::invalid_coordinate, "nonfinite mapped input");
        }
        return x;
    }

    std::vector<double> scalars(Cancellation cancel) const {
        std::vector<double> result;
        const auto n = count(1);
        result.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            cancel.poll(i);
            result.push_back(at(i));
        }
        return result;
    }

    template<class Point>
    std::vector<Point> points(Cancellation cancel) const {
        std::vector<Point> result;
        const auto n = count(3);
        result.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            cancel.poll(i);
            result.push_back({at(3 * i), at(3 * i + 1), at(3 * i + 2)});
        }
        return result;
    }
};

template<class T>
PyObject* packed(const std::vector<T>& values) {
    static_assert(sizeof(T) == 8);
    if (values.size() > static_cast<std::size_t>(PY_SSIZE_T_MAX) / sizeof(T)) {
        return PyErr_Format(PyExc_OverflowError, "mapped result too large");
    }
    if (PyErr_CheckSignals() != 0) return nullptr;
    return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(values.data()),
                                     static_cast<Py_ssize_t>(values.size() * sizeof(T)));
}

PyObject* demand(PyObject*, PyObject* args) {
    PyObject *lengths, *sizes;
    if (!PyArg_ParseTuple(args, "SS:mapped_demand", &lengths, &sizes)) return nullptr;
    const Doubles l(lengths), s(sizes);
    std::vector<double> result;
    if (!run_kernel([&](Cancellation cancel) {
        result = core::cumulative_demand(l.scalars(cancel), s.scalars(cancel), cancel);
    }, reject_input)) return nullptr;
    return packed(result);
}

PyObject* blend(PyObject*, PyObject* args) {
    PyObject *a, *b, *c, *d, *u, *v;
    if (!PyArg_ParseTuple(args, "SSSSSS:mapped_coons", &a, &b, &c, &d, &u, &v)) return nullptr;
    const Doubles sa(a), sb(b), sc(c), sd(d), su(u), sv(v);
    std::vector<double> result;
    if (!run_kernel([&](Cancellation cancel) {
        const core::Boundary sides{sa.points<core::XYZ>(cancel), sb.points<core::XYZ>(cancel),
                                   sc.points<core::XYZ>(cancel), sd.points<core::XYZ>(cancel)};
        const core::Stations axes{su.scalars(cancel), sv.scalars(cancel)};
        result = core::coons_grid(sides, axes, cancel);
    }, reject_input)) return nullptr;
    return packed(result);
}

PyObject* offsets(PyObject*, PyObject* args) {
    Py_ssize_t rows, columns, step, start, count;
    if (!PyArg_ParseTuple(args, "nnnnn:mapped_offsets", &rows, &columns, &step, &start, &count)) {
        return nullptr;
    }
    if (rows < 0 || columns < 0 || step < 0 || start < 0 || count < 0) {
        reject_input("negative mapped layout argument");
        return nullptr;
    }
    std::vector<core::Row> result;
    if (!run_kernel([&](Cancellation cancel) {
        result = core::Layout(rows, columns, step).offsets(start, count, cancel);
    }, reject_input)) return nullptr;
    return packed(result);
}

PyObject* quality(PyObject*, PyObject* args) {
    PyObject* grid;
    Py_ssize_t rows, columns, step;
    if (!PyArg_ParseTuple(args, "Snnn:mapped_quality", &grid, &rows, &columns, &step)) {
        return nullptr;
    }
    if (rows < 0 || columns < 0 || step < 0) {
        reject_input("negative mapped layout argument");
        return nullptr;
    }
    const Doubles samples(grid);
    std::vector<double> result;
    if (!run_kernel([&](Cancellation cancel) {
        const core::Layout layout(rows, columns, step);
        if (samples.count(3) != layout.stations()) {
            throw MeshError(ErrorCode::invalid_connectivity, "mapped quality grid size mismatch");
        }
        const auto points = samples.points<anymesher_quality_native::Point3>(cancel);
        result.reserve(core::product(layout.size(), 6));
        for (std::size_t i = 0; i < layout.size(); ++i) {
            cancel.poll(i);
            const auto q = core::corner_quality(layout, points, i);
            result.insert(result.end(), {q.area, q.aspect, q.minimum_angle, q.maximum_angle,
                                         q.jacobian, q.warpage});
        }
        cancel.check();
    }, reject_input)) return nullptr;
    return packed(result);
}

}  // namespace mapped_binding
