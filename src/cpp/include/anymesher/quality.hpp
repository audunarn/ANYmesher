#pragma once

#include <anymesher/triangulation.hpp>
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

namespace anymesher_quality_native {

using anymesher_native::Index;
using anymesher_native::Point;
using anymesher_native::robust_orient;

inline bool point_on_segment(
    const Point& point,
    const Point& first,
    const Point& second,
    double tolerance) {
    const double dx = second.x - first.x;
    const double dy = second.y - first.y;
    const double length = std::hypot(dx, dy);
    if (std::abs(robust_orient(first, second, point)) >
        tolerance * std::max(1.0, length)) {
        return false;
    }
    return point.x >= std::min(first.x, second.x) - tolerance &&
           point.x <= std::max(first.x, second.x) + tolerance &&
           point.y >= std::min(first.y, second.y) - tolerance &&
           point.y <= std::max(first.y, second.y) + tolerance;
}

inline bool point_in_ring(
    const Point& point,
    const std::vector<Point>& points,
    const std::vector<Index>& ring,
    double tolerance) {
    bool inside = false;
    for (std::size_t index = 0; index < ring.size(); ++index) {
        const Point& first = points[static_cast<std::size_t>(ring[index])];
        const Point& second = points[static_cast<std::size_t>(
            ring[(index + 1) % ring.size()])];
        if (point_on_segment(point, first, second, tolerance)) {
            return true;
        }
        const bool straddles = (first.y > point.y) != (second.y > point.y);
        if (straddles) {
            const double crossing = first.x +
                (point.y - first.y) * (second.x - first.x) /
                (second.y - first.y);
            if (point.x < crossing) {
                inside = !inside;
            }
        }
    }
    return inside;
}

inline bool on_ring(
    const Point& point,
    const std::vector<Point>& points,
    const std::vector<Index>& ring,
    double tolerance) {
    for (std::size_t index = 0; index < ring.size(); ++index) {
        if (point_on_segment(
                point,
                points[static_cast<std::size_t>(ring[index])],
                points[static_cast<std::size_t>(ring[(index + 1) % ring.size()])],
                tolerance)) {
            return true;
        }
    }
    return false;
}

inline bool quality_proper_intersection(
    const Point& a,
    const Point& b,
    const Point& c,
    const Point& d) {
    const double first = robust_orient(a, b, c);
    const double second = robust_orient(a, b, d);
    const double third = robust_orient(c, d, a);
    const double fourth = robust_orient(c, d, b);
    return first * second < 0.0 && third * fourth < 0.0;
}

struct ValidationEdge {
    Index first = -1;
    Index second = -1;
    ValidationEdge() = default;
    ValidationEdge(Index a, Index b) : first(std::min(a, b)), second(std::max(a, b)) {}
    bool operator<(const ValidationEdge& other) const {
        return std::tie(first, second) < std::tie(other.first, other.second);
    }
};

struct ValidationEdgeBox {
    ValidationEdge edge;
    double minimum_x = 0.0;
    double maximum_x = 0.0;
    double minimum_y = 0.0;
    double maximum_y = 0.0;
};

inline double ring_area(
    const std::vector<Point>& points,
    const std::vector<Index>& ring) {
    double area = 0.0;
    for (std::size_t index = 0; index < ring.size(); ++index) {
        const Point& first = points[static_cast<std::size_t>(ring[index])];
        const Point& second = points[static_cast<std::size_t>(
            ring[(index + 1) % ring.size()])];
        area += first.x * second.y - first.y * second.x;
    }
    return 0.5 * area;
}

struct Point3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

inline Point3 subtract(const Point3& first, const Point3& second) {
    return {first.x - second.x, first.y - second.y, first.z - second.z};
}

inline Point3 cross(const Point3& first, const Point3& second) {
    return {
        first.y * second.z - first.z * second.y,
        first.z * second.x - first.x * second.z,
        first.x * second.y - first.y * second.x,
    };
}

inline double dot(const Point3& first, const Point3& second) {
    return first.x * second.x + first.y * second.y + first.z * second.z;
}

inline double norm(const Point3& value) {
    return std::sqrt(dot(value, value));
}

inline Point3 add(const Point3& first, const Point3& second) {
    return {first.x + second.x, first.y + second.y, first.z + second.z};
}

struct RecombineEdge {
    Index first = -1;
    Index second = -1;
    RecombineEdge() = default;
    RecombineEdge(Index a, Index b) : first(std::min(a, b)), second(std::max(a, b)) {}
    bool operator<(const RecombineEdge& other) const {
        return std::tie(first, second) < std::tie(other.first, other.second);
    }
    bool operator==(const RecombineEdge& other) const {
        return first == other.first && second == other.second;
    }
};

struct QuadMetrics {
    double area = 0.0;
    double aspect = 0.0;
    double minimum_angle = 0.0;
    double maximum_angle = 0.0;
    double jacobian = 0.0;
    double warpage = 0.0;
};

inline QuadMetrics quad_metrics(
    const std::vector<Point3>& points,
    const std::array<Index, 4>& corners) {
    std::array<double, 4> lengths{};
    std::array<double, 4> angles{};
    std::array<double, 4> jacobians{};
    Point3 reference{};
    for (int index = 0; index < 4; ++index) {
        reference = add(reference, cross(
            points[static_cast<std::size_t>(corners[index])],
            points[static_cast<std::size_t>(corners[(index + 1) % 4])]));
    }
    const double reference_norm = norm(reference);
    if (reference_norm > 0.0) {
        reference.x /= reference_norm;
        reference.y /= reference_norm;
        reference.z /= reference_norm;
    }
    for (int index = 0; index < 4; ++index) {
        const Point3 outgoing = subtract(
            points[static_cast<std::size_t>(corners[(index + 1) % 4])],
            points[static_cast<std::size_t>(corners[index])]);
        const Point3 incoming = subtract(
            points[static_cast<std::size_t>(corners[(index + 3) % 4])],
            points[static_cast<std::size_t>(corners[index])]);
        lengths[index] = norm(outgoing);
        const double denominator = std::max(
            lengths[index] * norm(incoming), 1.0e-300);
        const double cosine = std::max(-1.0, std::min(1.0, dot(outgoing, incoming) / denominator));
        angles[index] = std::acos(cosine) * 180.0 / std::acos(-1.0);
        jacobians[index] = dot(cross(outgoing, incoming), reference) / denominator;
    }
    const Point3 first_cross = cross(
        subtract(points[static_cast<std::size_t>(corners[1])], points[static_cast<std::size_t>(corners[0])]),
        subtract(points[static_cast<std::size_t>(corners[2])], points[static_cast<std::size_t>(corners[0])]));
    const Point3 second_cross = cross(
        subtract(points[static_cast<std::size_t>(corners[2])], points[static_cast<std::size_t>(corners[0])]),
        subtract(points[static_cast<std::size_t>(corners[3])], points[static_cast<std::size_t>(corners[0])]));
    const double first_norm = norm(first_cross);
    const double second_norm = norm(second_cross);
    double warpage = 1.0;
    if (first_norm > 0.0 && second_norm > 0.0) {
        const Point3 first_unit = {
            first_cross.x / first_norm, first_cross.y / first_norm,
            first_cross.z / first_norm};
        const Point3 second_unit = {
            second_cross.x / second_norm, second_cross.y / second_norm,
            second_cross.z / second_norm};
        warpage = std::atan2(norm(cross(first_unit, second_unit)),
                            dot(first_unit, second_unit)) / std::acos(-1.0);
    }
    return {
        0.5 * (first_norm + second_norm),
        *std::max_element(lengths.begin(), lengths.end()) /
            std::max(*std::min_element(lengths.begin(), lengths.end()), 1.0e-300),
        *std::min_element(angles.begin(), angles.end()),
        *std::max_element(angles.begin(), angles.end()),
        *std::min_element(jacobians.begin(), jacobians.end()),
        warpage,
    };
}

struct RecombineCandidate {
    Index first = -1;
    Index second = -1;
    RecombineEdge shared;
    std::array<Index, 4> corners{};
    double score = 0.0;
    QuadMetrics metrics;
};

inline QuadMetrics triangle_metrics(
    const std::vector<Point3>& points,
    const std::array<Index, 3>& corners) {
    std::array<double, 3> lengths{};
    std::array<double, 3> angles{};
    std::array<double, 3> jacobians{};
    Point3 reference{};
    for (int index = 0; index < 3; ++index) {
        reference = add(reference, cross(
            points[static_cast<std::size_t>(corners[index])],
            points[static_cast<std::size_t>(corners[(index + 1) % 3])]));
    }
    const double reference_norm = norm(reference);
    if (reference_norm > 0.0) {
        reference.x /= reference_norm;
        reference.y /= reference_norm;
        reference.z /= reference_norm;
    }
    for (int index = 0; index < 3; ++index) {
        const Point3 outgoing = subtract(
            points[static_cast<std::size_t>(corners[(index + 1) % 3])],
            points[static_cast<std::size_t>(corners[index])]);
        const Point3 incoming = subtract(
            points[static_cast<std::size_t>(corners[(index + 2) % 3])],
            points[static_cast<std::size_t>(corners[index])]);
        lengths[index] = norm(outgoing);
        const double denominator = std::max(lengths[index] * norm(incoming), 1.0e-300);
        const double cosine = std::max(-1.0, std::min(1.0, dot(outgoing, incoming) / denominator));
        angles[index] = std::acos(cosine) * 180.0 / std::acos(-1.0);
        jacobians[index] = dot(cross(outgoing, incoming), reference) / denominator;
    }
    const Point3 area_cross = cross(
        subtract(points[static_cast<std::size_t>(corners[1])], points[static_cast<std::size_t>(corners[0])]),
        subtract(points[static_cast<std::size_t>(corners[2])], points[static_cast<std::size_t>(corners[0])]));
    return {
        0.5 * norm(area_cross),
        *std::max_element(lengths.begin(), lengths.end()) /
            std::max(*std::min_element(lengths.begin(), lengths.end()), 1.0e-300),
        *std::min_element(angles.begin(), angles.end()),
        *std::max_element(angles.begin(), angles.end()),
        *std::min_element(jacobians.begin(), jacobians.end()),
        0.0,
    };
}

}  // namespace anymesher_quality_native
