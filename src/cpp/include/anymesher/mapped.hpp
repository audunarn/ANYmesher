#pragma once

#include <anymesher/operation.hpp>
#include <anymesher/quality.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace anymesher::mapped {

using XYZ = std::array<double, 3>;
using Row = std::int64_t;
constexpr std::size_t batch_limit = 2048;

// Inputs are samples from the owner, in increasing parameter order. The
// caller resolves edge orientation and shared IDs before invoking the core.
struct Boundary {
    std::vector<XYZ> a, b, c, d;
};

struct Stations {
    std::vector<double> u, v;
};

inline std::size_t product(std::size_t a, std::size_t b) {
    if (b && a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::length_error("mapped grid size overflow");
    }
    return a * b;
}

// Integrate sampled segment demand in traversal order, as in np.cumsum.
// Interpolation and rounding of division counts stay with the seeding solver.
inline std::vector<double> cumulative_demand(const std::vector<double>& lengths,
        const std::vector<double>& sizes, Cancellation cancel = {}) {
    cancel.check();
    if (lengths.empty() || lengths.size() != sizes.size()) {
        throw MeshError(ErrorCode::invalid_connectivity, "inconsistent mapped sizing samples");
    }
    std::vector<double> result;
    result.reserve(lengths.size() + 1);
    result.push_back(0.0);
    for (std::size_t i = 0; i < lengths.size(); ++i) {
        cancel.poll(i);
        if (!std::isfinite(lengths[i]) || lengths[i] < 0.0 ||
            !std::isfinite(sizes[i]) || sizes[i] <= 0.0) {
            throw MeshError(ErrorCode::invalid_coordinate, "invalid mapped sizing sample");
        }
        const double next = result.back() + lengths[i] / sizes[i];
        if (!std::isfinite(next)) {
            throw MeshError(ErrorCode::invalid_coordinate, "nonfinite mapped demand");
        }
        result.push_back(next);
    }
    cancel.check();
    return result;
}

inline void check_axis(const std::vector<double>& axis, Cancellation cancel) {
    if (axis.size() < 2 || axis.front() != 0.0 || axis.back() != 1.0) {
        throw MeshError(ErrorCode::invalid_coordinate, "mapped stations must span [0, 1]");
    }
    for (std::size_t i = 1; i < axis.size(); ++i) {
        cancel.poll(i);
        if (!(axis[i] > axis[i - 1])) {
            throw MeshError(ErrorCode::invalid_coordinate, "mapped stations must increase");
        }
    }
}

// Preserve the grouping in mapped.coons_grid, including at boundary stations.
// The complete grid is needed for the fold test, even for serendipity cells.
inline std::vector<double> coons_grid(const Boundary& sides, const Stations& stations,
                                      Cancellation cancel = {}) {
    cancel.check();
    const auto nu = stations.u.size(), nv = stations.v.size();
    if (sides.a.size() != nu || sides.c.size() != nu ||
        sides.b.size() != nv || sides.d.size() != nv) {
        throw MeshError(ErrorCode::invalid_connectivity, "inconsistent mapped boundary counts");
    }
    check_axis(stations.u, cancel);
    check_axis(stations.v, cancel);
    if (sides.a.front() != sides.d.front() || sides.a.back() != sides.b.front() ||
        sides.c.front() != sides.d.back() || sides.c.back() != sides.b.back()) {
        throw MeshError(ErrorCode::invalid_connectivity, "inconsistent mapped corner samples");
    }
    std::vector<double> result;
    result.reserve(product(product(nu, nv), 3));
    for (std::size_t i = 0; i < nu; ++i) {
        const double u = stations.u[i];
        for (std::size_t j = 0; j < nv; ++j) {
            cancel.poll(i * nv + j);
            const double v = stations.v[j];
            for (std::size_t k = 0; k < 3; ++k) {
                // Separate products from sums even under MSVC /fp:contract.
                const double p00 = (1.0 - u) * (1.0 - v) * sides.a.front()[k];
                const double p10 = u * (1.0 - v) * sides.a.back()[k];
                const double p11 = u * v * sides.c.back()[k];
                const double p01 = (1.0 - u) * v * sides.c.front()[k];
                const double a = (1.0 - v) * sides.a[i][k];
                const double c = v * sides.c[i][k];
                const double d = (1.0 - u) * sides.d[j][k];
                const double b = u * sides.b[j][k];
                const double x = a + c + d + b - (p00 + p10 + p11 + p01);
                if (!std::isfinite(x)) {
                    throw MeshError(ErrorCode::invalid_coordinate, "nonfinite mapped coordinate");
                }
                result.push_back(x);
            }
        }
    }
    cancel.check();
    return result;
}

// Station rows are local offsets, never external IDs. The host indexes the
// already seeded grid so reversed sides retain their original identities.
class Layout {
    std::size_t columns_, step_, nv_, cells_, stations_;
public:
    Layout(std::size_t rows, std::size_t columns, std::size_t step)
        : columns_(columns), step_(step) {
        if ((step != 1 && step != 2) || rows < 2 || columns < 2 ||
            (rows - 1) % step || (columns - 1) % step) {
            throw MeshError(ErrorCode::invalid_connectivity, "invalid mapped station layout");
        }
        stations_ = product(rows, columns);
        if (stations_ > static_cast<std::size_t>(std::numeric_limits<Row>::max())) {
            throw std::length_error("mapped station index overflow");
        }
        nv_ = (columns - 1) / step;
        cells_ = ((rows - 1) / step) * nv_;
    }

    std::size_t size() const noexcept { return cells_; }
    std::size_t width() const noexcept { return 4 * step_; }
    std::size_t stations() const noexcept { return stations_; }

    std::array<Row, 8> cell(std::size_t row) const {
        if (row >= cells_) {
            throw MeshError(ErrorCode::invalid_connectivity, "mapped cell out of range");
        }
        const auto i = (row / nv_) * step_, j = (row % nv_) * step_;
        const auto at = [&](std::size_t di, std::size_t dj) {
            return static_cast<Row>((i + di) * columns_ + j + dj);
        };
        std::array<Row, 8> out{at(0, 0), at(step_, 0), at(step_, step_), at(0, step_)};
        if (step_ == 2) {
            out[4] = at(1, 0);
            out[5] = at(2, 1);
            out[6] = at(1, 2);
            out[7] = at(0, 1);
        }
        return out;
    }

    std::vector<Row> offsets(std::size_t start, std::size_t count,
                             Cancellation cancel = {}) const {
        cancel.check();
        if (start > cells_ || count > cells_ - start || count > batch_limit) {
            throw MeshError(ErrorCode::invalid_connectivity, "invalid mapped cell batch");
        }
        std::vector<Row> result;
        result.reserve(count * width());
        for (std::size_t i = 0; i < count; ++i) {
            const auto indices = cell(start + i);
            result.insert(result.end(), indices.begin(), indices.begin() + width());
        }
        cancel.check();
        return result;
    }
};

// Report the same corner measures as quality_v2.quad_quality. These measures
// do not replace grid_folds or validate high-order geometry.
inline anymesher_quality_native::QuadMetrics corner_quality(const Layout& layout,
        const std::vector<anymesher_quality_native::Point3>& grid, std::size_t row) {
    if (grid.size() != layout.stations()) {
        throw MeshError(ErrorCode::invalid_connectivity, "mapped quality grid size mismatch");
    }
    const auto ids = layout.cell(row);
    return anymesher_quality_native::quad_metrics(grid, {ids[0], ids[1], ids[2], ids[3]});
}

}  // namespace anymesher::mapped
