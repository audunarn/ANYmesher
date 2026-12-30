#pragma once

#include <cstddef>
#include <stdexcept>

namespace anymesher {

enum class ErrorCode {
    cancelled,
    invalid_id,
    duplicate_id,
    invalid_coordinate,
    invalid_connectivity,
    missing_node,
    nonmanifold,
};

class MeshError : public std::runtime_error {
public:
    const ErrorCode code;

    MeshError(ErrorCode reason, const char* message)
        : std::runtime_error(message), code(reason) {}
};

// Borrowed for a synchronous call only. The caller owns the context and
// synchronizes any shared state. A true return requests cancellation.
struct Cancellation {
    bool (*requested)(void*) = nullptr;
    void* context = nullptr;

    void check() const {
        if (requested && requested(context)) {
            throw MeshError(ErrorCode::cancelled, "mesh operation cancelled");
        }
    }

    void poll(std::size_t row) const {
        if (row != 0 && row % 4096 == 0) check();
    }
};

}  // namespace anymesher
