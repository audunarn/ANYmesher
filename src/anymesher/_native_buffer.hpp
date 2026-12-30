#pragma once

#include <Python.h>

#include <cstdint>
#include <cstring>
#include <limits>

namespace anymesher_buffer {

// The caller validates native format, item size, dimensions and bounds.
// Even a C-contiguous buffer can start at an unaligned byte offset.
template<class T>
inline T load(const char* address) noexcept {
    T value;
    std::memcpy(&value, address, sizeof(value));
    return value;
}

inline const char* address_at(const Py_buffer& view, Py_ssize_t row, Py_ssize_t column) {
    const char* address = static_cast<const char*>(view.buf) + row * view.strides[0];
    return view.ndim == 1 ? address : address + column * view.strides[1];
}

template<class T>
inline T scalar_at(const Py_buffer& view, Py_ssize_t row, Py_ssize_t column = 0) {
    return load<T>(address_at(view, row, column));
}

inline bool is_integer(const Py_buffer& view) {
    if (view.format == nullptr) {
        return false;
    }
    const char prefix = view.format[0];
    if (prefix == '<' || prefix == '>' || prefix == '!') {
        return false;
    }
    const char code = (prefix == '=' || prefix == '@')
                          ? view.format[1]
                          : prefix;
    const bool integer_code =
        code == 'b' || code == 'B' || code == 'h' || code == 'H' ||
        code == 'i' || code == 'I' || code == 'l' || code == 'L' ||
        code == 'q' || code == 'Q';
    return integer_code &&
           (view.itemsize == 1 || view.itemsize == 2 ||
            view.itemsize == 4 || view.itemsize == 8);
}

// The supported integer formats use native byte order. Values outside the
// signed index range retain the existing negative-index refusal sentinel.
inline std::int64_t integer_at(const Py_buffer& view, Py_ssize_t row, Py_ssize_t column = 0) {
    const char* address = address_at(view, row, column);
    const char prefix = view.format[0];
    const char code = (prefix == '=' || prefix == '@')
                          ? view.format[1]
                          : prefix;
    const bool is_unsigned =
        code == 'B' || code == 'H' || code == 'I' ||
        code == 'L' || code == 'Q';
    if (!is_unsigned) {
        switch (view.itemsize) {
            case 1: return load<std::int8_t>(address);
            case 2: return load<std::int16_t>(address);
            case 4: return load<std::int32_t>(address);
            case 8: return load<std::int64_t>(address);
            default: return -1;
        }
    }
    std::uint64_t value = 0;
    switch (view.itemsize) {
        case 1: value = load<std::uint8_t>(address); break;
        case 2: value = load<std::uint16_t>(address); break;
        case 4: value = load<std::uint32_t>(address); break;
        case 8: value = load<std::uint64_t>(address); break;
        default: return -1;
    }
    if (value > static_cast<std::uint64_t>(
                    std::numeric_limits<std::int64_t>::max())) {
        return -1;
    }
    return static_cast<std::int64_t>(value);
}

}  // namespace anymesher_buffer
