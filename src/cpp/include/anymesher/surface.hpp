#pragma once

#include <anymesher/ieee.hpp>
#include <cstddef>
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

namespace anymesher_native_v2 {

using Index = std::int64_t;
using Point = std::array<double, 2>;
using Edge = std::pair<Index, Index>;
using Triangle = std::array<Index, 3>;

struct GeometryLimited : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct PredicateUncertain : std::runtime_error {
    using std::runtime_error::runtime_error;
};

inline Edge edge(Index first, Index second) {
    return first < second ? Edge{first, second} : Edge{second, first};
}

inline long double orient(const Point& a, const Point& b, const Point& c) {
    const double ax = a[0] - c[0];
    const double ay = a[1] - c[1];
    const double bx = b[0] - c[0];
    const double by = b[1] - c[1];
    const double determinant = ax * by - ay * bx;
    const double error = 8.0 * std::numeric_limits<double>::epsilon() *
                         (std::abs(ax * by) + std::abs(ay * bx));
    if (!(std::abs(determinant) > error)) {  // NaN is uncertain too
        throw PredicateUncertain("orientation requires the adaptive Python predicate");
    }
    return static_cast<long double>(determinant);
}

inline long double in_circle(
    const Point& a, const Point& b, const Point& c, const Point& d) {
    const double ax = a[0] - d[0];
    const double ay = a[1] - d[1];
    const double bx = b[0] - d[0];
    const double by = b[1] - d[1];
    const double cx = c[0] - d[0];
    const double cy = c[1] - d[1];
    const double first = (ax * ax + ay * ay) * (bx * cy - by * cx);
    const double second = (bx * bx + by * by) * (ax * cy - ay * cx);
    const double third = (cx * cx + cy * cy) * (ax * by - ay * bx);
    long double result =
        static_cast<long double>(first) - static_cast<long double>(second) +
        static_cast<long double>(third);
    // The permanent: a bound taken after the cross products cancel can
    // certify a sign that is pure roundoff.
    const long double scale =
        static_cast<long double>((ax * ax + ay * ay) * (std::abs(bx * cy) + std::abs(by * cx))) +
        static_cast<long double>((bx * bx + by * by) * (std::abs(ax * cy) + std::abs(ay * cx))) +
        static_cast<long double>((cx * cx + cy * cy) * (std::abs(ax * by) + std::abs(ay * bx)));
    if (!(std::abs(result) >  // NaN is uncertain too
          32.0L * std::numeric_limits<double>::epsilon() * scale)) {
        throw PredicateUncertain("in-circle test requires the adaptive Python predicate");
    }
    if (orient(a, b, c) < 0.0L) {
        result = -result;
    }
    return result;
}

inline Triangle canonical(Triangle value, const std::vector<Point>& points) {
    if (orient(points[static_cast<std::size_t>(value[0])],
               points[static_cast<std::size_t>(value[1])],
               points[static_cast<std::size_t>(value[2])]) < 0.0L) {
        std::swap(value[1], value[2]);
    }
    auto iterator = std::min_element(value.begin(), value.end());
    std::rotate(value.begin(), iterator, value.end());
    return value;
}

using Metric2 = std::array<double, 4>;

inline Edge flip_edge(Index first, Index second) {
    return first < second ? Edge{first, second} : Edge{second, first};
}

inline std::array<Edge, 3> flip_triangle_edges(const Triangle& value) {
    return {
        flip_edge(value[0], value[1]),
        flip_edge(value[1], value[2]),
        flip_edge(value[2], value[0]),
    };
}

inline double flip_mean_ratio(
    const std::vector<Point>& points,
    const std::vector<Metric2>& metrics,
    const Triangle& triangle,
    long double doubled_area) {
    const auto& p0 = points[static_cast<std::size_t>(triangle[0])];
    const auto& p1 = points[static_cast<std::size_t>(triangle[1])];
    const auto& p2 = points[static_cast<std::size_t>(triangle[2])];
    double m00 = 0.0;
    double m01 = 0.0;
    double m11 = 0.0;
    for (const Index node : triangle) {
        const auto& metric = metrics[static_cast<std::size_t>(node)];
        m00 += metric[0] / 3.0;
        m01 += (metric[1] + metric[2]) / 6.0;
        m11 += metric[3] / 3.0;
    }
    const double determinant = m00 * m11 - m01 * m01;
    if (!(determinant > 0.0) || !std::isfinite(determinant)) {
        throw std::runtime_error("local-edge-flip metric is not positive definite");
    }
    const std::array<Point, 3> vectors{{
        Point{p1[0] - p0[0], p1[1] - p0[1]},
        Point{p2[0] - p1[0], p2[1] - p1[1]},
        Point{p0[0] - p2[0], p0[1] - p2[1]},
    }};
    double squared_length_sum = 0.0;
    for (const Point& vector : vectors) {
        squared_length_sum +=
            m00 * vector[0] * vector[0]
            + 2.0 * m01 * vector[0] * vector[1]
            + m11 * vector[1] * vector[1];
    }
    if (!(squared_length_sum > 0.0) || !std::isfinite(squared_length_sum)) {
        return 0.0;
    }
    return static_cast<double>(
        2.0L * std::sqrt(3.0L) * doubled_area
        * std::sqrt(static_cast<long double>(determinant))
        / static_cast<long double>(squared_length_sum));
}

struct SmoothCell {
    std::array<Index, 4> nodes{};
    int size = 0;
    int sign = 0;
};

}  // namespace anymesher_native_v2
