#pragma once

#include <anymesher/operation.hpp>
#include <anymesher/predicates.hpp>
#include <anymesher/triangulation.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <utility>
#include <vector>

namespace anymesher {

using Id = long long;
using Triangle = std::array<Id, 3>;
using Edge = std::pair<Id, Id>;

struct Incidence {
    Id left = -1;
    Id right = -1;
};

using Adjacency = std::map<Edge, Incidence>;

namespace detail {

// Input traversal defines incident order. The map fixes output edge order.
inline bool add_edge(Adjacency& edges, Id a, Id b, Id owner) {
    auto& incident = edges[std::minmax(a, b)];
    if (incident.left == -1) {
        incident.left = owner;
    } else if (incident.right == -1) {
        incident.right = owner;
    } else {
        return false;
    }
    return true;
}

}  // namespace detail

// Compatibility path for dense zero-based triangle rows. Unlike a new
// mesh, the legacy buffer can contain repeated indices and no point table.
template<class ReadTriangle>
Adjacency triangle_adjacency(std::size_t count, ReadTriangle read, Cancellation cancel = {}) {
    cancel.check();
    if (count > static_cast<std::size_t>(std::numeric_limits<Id>::max())) {
        throw std::length_error("too many triangle rows");
    }
    Adjacency edges;
    bool nonmanifold = false;
    for (std::size_t row = 0; row < count; ++row) {
        cancel.poll(row);
        const Triangle tri = read(row);
        if (tri[0] < 0 || tri[1] < 0 || tri[2] < 0) {
            throw MeshError(ErrorCode::invalid_connectivity,
                            "triangle connectivity contains a negative index");
        }
        for (int j = 0; j < 3; ++j) {
            if (!detail::add_edge(edges, tri[j], tri[(j + 1) % 3], static_cast<Id>(row))) {
                // A later negative index takes precedence in the Python API.
                nonmanifold = true;
            }
        }
    }
    if (nonmanifold) {
        throw MeshError(ErrorCode::nonmanifold,
                        "triangle connectivity contains a nonmanifold edge");
    }
    cancel.check();
    return edges;
}

template<class ReadPoint, class ReadTriangle>
std::vector<double> orient2d_many(std::size_t point_count, std::size_t count,
                                  ReadPoint point, ReadTriangle read,
                                  Cancellation cancel = {}) {
    cancel.check();
    std::vector<double> values;
    values.reserve(count);
    for (std::size_t row = 0; row < count; ++row) {
        cancel.poll(row);
        const Triangle tri = read(row);
        for (Id id : tri) {
            if (id < 0 || static_cast<unsigned long long>(id) >= point_count) {
                throw MeshError(ErrorCode::missing_node,
                                "triangle connectivity references a missing point");
            }
        }
        const auto a = point(tri[0]);
        const auto b = point(tri[1]);
        const auto c = point(tri[2]);
        const double estimate = static_cast<double>(
            orient2d_value(a[0], a[1], b[0], b[1], c[0], c[1]));
        // On MSVC even the long-double estimate has binary64 precision.
        // Bound the products at the same anchor as the estimate, then use
        // the existing adaptive predicate when its sign is uncertain.
        const double left = (b[0] - a[0]) * (c[1] - a[1]);
        const double right = (b[1] - a[1]) * (c[0] - a[0]);
        const double error = 8.0 * std::numeric_limits<double>::epsilon() *
                             (std::abs(left) + std::abs(right));
        if (std::abs(estimate) > error || !std::isfinite(estimate)) {
            values.push_back(estimate);
        } else {
            values.push_back(anymesher_native::robust_orient(
                {a[0], a[1]}, {b[0], b[1]}, {c[0], c[1]}));
        }
    }
    cancel.check();
    return values;
}

}  // namespace anymesher
