#pragma once

#include <anymesher/quality.hpp>

namespace anymesher_quality_native {

// Readers are synchronous views over host-owned input. All outputs are
// private scratch until the binding has checked completion.
struct QualitySignalInterrupted {};

template<class SegmentAt>
void segment_memberships(const std::vector<Point>& points, Index segment_count,
                         SegmentAt segment_at, double tolerance,
                         std::vector<std::vector<std::pair<double, Index>>>& memberships) {
    memberships.resize(static_cast<std::size_t>(segment_count));
    for (Index segment_row = 0;
         segment_row < segment_count;
         ++segment_row) {
        const Index first = segment_at(segment_row, 0);
        const Index second = segment_at(segment_row, 1);
        if (first < 0 || second < 0 || first >= static_cast<Index>(points.size()) ||
            second >= static_cast<Index>(points.size()) || first == second) {
            throw std::runtime_error("segment references an invalid point row");
        }
        const Point& start = points[static_cast<std::size_t>(first)];
        const Point& end = points[static_cast<std::size_t>(second)];
        const double dx = end.x - start.x;
        const double dy = end.y - start.y;
        const double denominator = dx * dx + dy * dy;
        auto& rows = memberships[static_cast<std::size_t>(segment_row)];
        for (Index row = 0; row < static_cast<Index>(points.size()); ++row) {
            const Point& point = points[static_cast<std::size_t>(row)];
            if (!point_on_segment(point, start, end, tolerance)) {
                continue;
            }
            double parameter =
                ((point.x - start.x) * dx + (point.y - start.y) * dy) /
                denominator;
            if (parameter >= -tolerance && parameter <= 1.0 + tolerance) {
                parameter = std::max(0.0, std::min(1.0, parameter));
                rows.emplace_back(parameter, row);
            }
        }
        std::sort(rows.begin(), rows.end());
    }
}

inline void classify_domain(const std::vector<Point>& points, const std::vector<Index>& outer,
        const std::vector<std::vector<Index>>& holes, double tolerance,
        std::vector<std::array<unsigned char, 3>>& classified) {
    classified.reserve(points.size());
    for (const Point& point : points) {
        const bool boundary = on_ring(point, points, outer, tolerance);
        const bool inside = point_in_ring(point, points, outer, tolerance);
        bool in_hole = false;
        for (const auto& hole : holes) {
            if (point_in_ring(point, points, hole, tolerance) &&
                !on_ring(point, points, hole, tolerance)) {
                in_hole = true;
                break;
            }
        }
        classified.push_back({
            static_cast<unsigned char>(boundary),
            static_cast<unsigned char>(inside),
            static_cast<unsigned char>(in_hole),
        });
    }
}

template<class TriangleAt, class Stop>
void validate_triangulation(const std::vector<Point>& points, const std::vector<Index>& outer,
        const std::vector<std::vector<Index>>& holes, const std::set<ValidationEdge>& required,
        const std::set<ValidationEdge>& boundary, const std::set<ValidationEdge>& mandatory,
        Index triangle_count, TriangleAt triangle_at, double tolerance, Stop stop_requested,
        std::vector<std::array<Index, 3>>& canonical) {
    std::size_t work = 0;
    const Index point_count = static_cast<Index>(points.size());
    std::set<std::array<Index, 3>> seen;
    std::map<ValidationEdge, std::vector<Index>> incidence;
    double area = 0.0;
    for (Index row = 0; row < triangle_count; ++row) {
        if (++work % 4096 == 0 && stop_requested()) {
            throw QualitySignalInterrupted{};
        }
        std::array<Index, 3> triangle{
            triangle_at(row, 0),
            triangle_at(row, 1),
            triangle_at(row, 2),
        };
        if (*std::min_element(triangle.begin(), triangle.end()) < 0 ||
            *std::max_element(triangle.begin(), triangle.end()) >= point_count ||
            triangle[0] == triangle[1] || triangle[1] == triangle[2] ||
            triangle[0] == triangle[2]) {
            throw std::runtime_error("native triangulation returned invalid connectivity");
        }
        double determinant = robust_orient(
            points[static_cast<std::size_t>(triangle[0])],
            points[static_cast<std::size_t>(triangle[1])],
            points[static_cast<std::size_t>(triangle[2])]);
        if (determinant < 0.0) {
            std::swap(triangle[1], triangle[2]);
            determinant = -determinant;
        }
        if (determinant <= 0.0) {
            throw std::runtime_error("native triangulation returned a zero-area cell");
        }
        if (!seen.insert(triangle).second) {
            throw std::runtime_error("native triangulation returned duplicate cells");
        }
        Point centroid{
            (points[static_cast<std::size_t>(triangle[0])].x +
             points[static_cast<std::size_t>(triangle[1])].x +
             points[static_cast<std::size_t>(triangle[2])].x) / 3.0,
            (points[static_cast<std::size_t>(triangle[0])].y +
             points[static_cast<std::size_t>(triangle[1])].y +
             points[static_cast<std::size_t>(triangle[2])].y) / 3.0,
        };
        bool inside = point_in_ring(centroid, points, outer, tolerance);
        for (const auto& hole : holes) {
            if (point_in_ring(centroid, points, hole, tolerance)) {
                inside = false;
                break;
            }
        }
        if (!inside) {
            throw std::runtime_error("native triangulation returned a cell outside the domain");
        }
        const Index output_row = static_cast<Index>(canonical.size());
        canonical.push_back(triangle);
        area += 0.5 * determinant;
        for (int local = 0; local < 3; ++local) {
            auto& rows = incidence[ValidationEdge(
                triangle[local], triangle[(local + 1) % 3])];
            rows.push_back(output_row);
            if (rows.size() > 2) {
                throw std::runtime_error("native triangulation returned nonmanifold incidence");
            }
        }
    }
    for (const auto& edge : required) {
        if (++work % 4096 == 0 && stop_requested()) {
            throw QualitySignalInterrupted{};
        }
        if (incidence.find(edge) == incidence.end()) {
            throw std::runtime_error("native triangulation omitted mandatory segments");
        }
    }
    for (const auto& edge : boundary) {
        if (++work % 4096 == 0 && stop_requested()) {
            throw QualitySignalInterrupted{};
        }
        const auto found = incidence.find(edge);
        if (found == incidence.end() || found->second.size() != 1) {
            throw std::runtime_error("native triangulation returned invalid boundary incidence");
        }
    }
    for (const auto& item : incidence) {
        if (++work % 4096 == 0 && stop_requested()) {
            throw QualitySignalInterrupted{};
        }
        if (item.second.size() == 1 && boundary.find(item.first) == boundary.end()) {
            throw std::runtime_error("native triangulation left open interior edges");
        }
    }
    for (const auto& edge : mandatory) {
        if (++work % 4096 == 0 && stop_requested()) {
            throw QualitySignalInterrupted{};
        }
        if (incidence.find(edge) == incidence.end()) {
            throw std::runtime_error("native triangulation omitted a mandatory interior constraint");
        }
    }
    std::vector<ValidationEdgeBox> edges;
    edges.reserve(incidence.size());
    for (const auto& item : incidence) {
        if (++work % 4096 == 0 && stop_requested()) {
            throw QualitySignalInterrupted{};
        }
        const Point& first = points[static_cast<std::size_t>(item.first.first)];
        const Point& second = points[static_cast<std::size_t>(item.first.second)];
        edges.push_back({
            item.first,
            std::min(first.x, second.x),
            std::max(first.x, second.x),
            std::min(first.y, second.y),
            std::max(first.y, second.y),
        });
    }
    std::sort(
        edges.begin(), edges.end(),
        [](const ValidationEdgeBox& first, const ValidationEdgeBox& second) {
            return std::tie(
                       first.minimum_x, first.maximum_x,
                       first.minimum_y, first.maximum_y,
                       first.edge.first, first.edge.second) <
                   std::tie(
                       second.minimum_x, second.maximum_x,
                       second.minimum_y, second.maximum_y,
                       second.edge.first, second.edge.second);
        });
    for (std::size_t first_row = 0; first_row < edges.size(); ++first_row) {
        const auto& first_box = edges[first_row];
        const auto& first_edge = first_box.edge;
        for (std::size_t second_row = first_row + 1; second_row < edges.size(); ++second_row) {
            if (++work % 4096 == 0 && stop_requested()) {
                throw QualitySignalInterrupted{};
            }
            const auto& second_box = edges[second_row];
            if (second_box.minimum_x > first_box.maximum_x + tolerance) {
                break;
            }
            if (second_box.minimum_y > first_box.maximum_y + tolerance ||
                first_box.minimum_y > second_box.maximum_y + tolerance) {
                continue;
            }
            const auto& second_edge = second_box.edge;
            const bool shared_endpoint =
                first_edge.first == second_edge.first ||
                first_edge.first == second_edge.second ||
                first_edge.second == second_edge.first ||
                first_edge.second == second_edge.second;
            if (shared_endpoint) {
                const Point& a = points[static_cast<std::size_t>(first_edge.first)];
                const Point& b = points[static_cast<std::size_t>(first_edge.second)];
                const Point& c = points[static_cast<std::size_t>(second_edge.first)];
                const Point& d = points[static_cast<std::size_t>(second_edge.second)];
                const bool overlap =
                    (first_edge.first != second_edge.first &&
                     first_edge.first != second_edge.second &&
                     point_on_segment(a, c, d, tolerance)) ||
                    (first_edge.second != second_edge.first &&
                     first_edge.second != second_edge.second &&
                     point_on_segment(b, c, d, tolerance)) ||
                    (second_edge.first != first_edge.first &&
                     second_edge.first != first_edge.second &&
                     point_on_segment(c, a, b, tolerance)) ||
                    (second_edge.second != first_edge.first &&
                     second_edge.second != first_edge.second &&
                     point_on_segment(d, a, b, tolerance));
                if (overlap) {
                    throw std::runtime_error(
                        "native triangulation returned crossing or overlapping edges");
                }
                continue;
            }
            const Point& a = points[static_cast<std::size_t>(first_edge.first)];
            const Point& b = points[static_cast<std::size_t>(first_edge.second)];
            const Point& c = points[static_cast<std::size_t>(second_edge.first)];
            const Point& d = points[static_cast<std::size_t>(second_edge.second)];
            if (quality_proper_intersection(a, b, c, d) ||
                point_on_segment(a, c, d, tolerance) ||
                point_on_segment(b, c, d, tolerance) ||
                point_on_segment(c, a, b, tolerance) ||
                point_on_segment(d, a, b, tolerance)) {
                throw std::runtime_error(
                    "native triangulation returned crossing or overlapping edges");
            }
        }
    }
    double expected_area = std::abs(ring_area(points, outer));
    for (const auto& hole : holes) {
        expected_area -= std::abs(ring_area(points, hole));
    }
    const double area_tolerance = std::max(
        tolerance * std::max(1.0, expected_area) *
            static_cast<double>(std::max<std::size_t>(16, boundary.size())),
        128.0 * std::numeric_limits<double>::epsilon() *
            std::max(1.0, expected_area));
    if (std::abs(area - expected_area) > area_tolerance) {
        throw std::runtime_error(
            "native triangulation coverage area does not match the prepared domain");
    }
    std::sort(canonical.begin(), canonical.end());
}

template<class ActiveRow, class NodeId, class TriangleId>
void recombine_decisions(const std::vector<Point3>& points,
        const std::vector<std::array<Index, 3>>& triangles,
        const std::set<RecombineEdge>& protected_edges, Index active_row_count,
        ActiveRow active_row_at, NodeId node_id_at, TriangleId triangle_id_at,
        double min_jacobian, double max_aspect, double min_angle, double max_angle,
        double max_warpage, long long max_exchange_work,
        std::vector<RecombineCandidate>& selected, Index& candidate_count, Index& rejected,
        Index& exchange_count, Index& exchange_work, bool& exchange_truncated) {
    // The raw extension can bypass MeshCore. Check the owned rows before
    // any corner is used to index the point or node-ID table.
    const Index point_count = static_cast<Index>(points.size());
    for (const auto& triangle : triangles) {
        for (Index node : triangle) {
            if (node < 0 || node >= point_count) {
                throw std::runtime_error("recombination triangle references an invalid node row");
            }
        }
    }
    const Index triangle_count = static_cast<Index>(triangles.size());
    std::map<RecombineEdge, std::vector<Index>> incidence;
    for (Index active = 0; active < active_row_count; ++active) {
        const Index row = active_row_at(active);
        if (row < 0 || row >= triangle_count) {
            throw std::runtime_error("active triangle row is invalid");
        }
        const auto& triangle = triangles[static_cast<std::size_t>(row)];
        for (int local = 0; local < 3; ++local) {
            incidence[RecombineEdge(triangle[local], triangle[(local + 1) % 3])].push_back(row);
        }
    }
    std::vector<RecombineCandidate> candidates;
    for (const auto& item : incidence) {
        if (item.second.size() != 2 || protected_edges.count(item.first)) {
            continue;
        }
        const Index first_row = item.second[0];
        const Index second_row = item.second[1];
        std::map<RecombineEdge, int> counts;
        for (Index row : {first_row, second_row}) {
            const auto& triangle = triangles[static_cast<std::size_t>(row)];
            for (int local = 0; local < 3; ++local) {
                ++counts[RecombineEdge(triangle[local], triangle[(local + 1) % 3])];
            }
        }
        std::vector<RecombineEdge> boundary;
        for (const auto& edge : counts) {
            if (edge.second == 1) {
                boundary.push_back(edge.first);
            }
        }
        if (boundary.size() != 4) {
            ++rejected;
            continue;
        }
        std::map<Index, std::vector<Index>> adjacency;
        for (const auto& edge : boundary) {
            adjacency[edge.first].push_back(edge.second);
            adjacency[edge.second].push_back(edge.first);
        }
        if (adjacency.size() != 4 || std::any_of(
                adjacency.begin(), adjacency.end(),
                [](const auto& value) { return value.second.size() != 2; })) {
            ++rejected;
            continue;
        }
        const auto stable_node = [&](Index row) {
            return std::make_pair(node_id_at(row), row);
        };
        Index start = adjacency.begin()->first;
        for (const auto& value : adjacency) {
            if (stable_node(value.first) < stable_node(start)) {
                start = value.first;
            }
        }
        auto starts = adjacency[start];
        std::sort(starts.begin(), starts.end(), [&](Index a, Index b) {
            return stable_node(a) < stable_node(b);
        });
        std::vector<std::array<Index, 4>> options;
        for (Index next : starts) {
            std::vector<Index> cycle{start, next};
            while (cycle.size() < 4) {
                auto choices = adjacency[cycle.back()];
                choices.erase(std::remove(
                    choices.begin(), choices.end(), cycle[cycle.size() - 2]), choices.end());
                if (choices.empty()) {
                    break;
                }
                cycle.push_back(choices.front());
            }
            if (cycle.size() == 4 && cycle[0] != cycle[1] && cycle[0] != cycle[2] &&
                cycle[0] != cycle[3] && cycle[1] != cycle[2] && cycle[1] != cycle[3] &&
                cycle[2] != cycle[3] &&
                std::find(adjacency[cycle[3]].begin(), adjacency[cycle[3]].end(), start) !=
                    adjacency[cycle[3]].end()) {
                options.push_back({cycle[0], cycle[1], cycle[2], cycle[3]});
            }
        }
        if (options.empty()) {
            ++rejected;
            continue;
        }
        Point3 reference{};
        for (Index row : {first_row, second_row}) {
            const auto& triangle = triangles[static_cast<std::size_t>(row)];
            reference = add(reference, cross(
                subtract(points[static_cast<std::size_t>(triangle[1])], points[static_cast<std::size_t>(triangle[0])]),
                subtract(points[static_cast<std::size_t>(triangle[2])], points[static_cast<std::size_t>(triangle[0])])));
        }
        std::vector<std::array<Index, 4>> aligned;
        for (const auto& cycle : options) {
            Point3 normal{};
            for (int local = 0; local < 4; ++local) {
                normal = add(normal, cross(
                    points[static_cast<std::size_t>(cycle[local])],
                    points[static_cast<std::size_t>(cycle[(local + 1) % 4])]));
            }
            if (dot(normal, reference) >= 0.0) {
                aligned.push_back(cycle);
            }
        }
        auto pool = aligned.empty() ? options : aligned;
        const auto cycle_key = [&](const std::array<Index, 4>& cycle) {
            return std::array<Index, 4>{
                node_id_at(cycle[0]),
                node_id_at(cycle[1]),
                node_id_at(cycle[2]),
                node_id_at(cycle[3]),
            };
        };
        const auto corners = *std::min_element(pool.begin(), pool.end(), [&](const auto& a, const auto& b) {
            return cycle_key(a) < cycle_key(b);
        });
        const QuadMetrics metrics = quad_metrics(points, corners);
        const bool finite = std::isfinite(metrics.area) && std::isfinite(metrics.aspect) &&
            std::isfinite(metrics.minimum_angle) && std::isfinite(metrics.maximum_angle) &&
            std::isfinite(metrics.jacobian) && std::isfinite(metrics.warpage);
        const bool acceptable = finite && metrics.jacobian >= min_jacobian &&
            metrics.aspect <= max_aspect && metrics.minimum_angle >= min_angle &&
            metrics.maximum_angle <= max_angle && metrics.warpage <= max_warpage;
        if (!acceptable) {
            ++rejected;
            continue;
        }
        const double score = metrics.jacobian -
            0.08 * std::log(std::max(metrics.aspect, 1.0)) -
            0.002 * std::max(0.0, 90.0 - metrics.minimum_angle) -
            0.002 * std::max(0.0, metrics.maximum_angle - 90.0) -
            0.25 * metrics.warpage;
        candidates.push_back({first_row, second_row, item.first, corners, score, metrics});
    }
    candidate_count = static_cast<Index>(candidates.size()) + rejected;
    const auto stable_candidate = [&](const RecombineCandidate& value) {
        const Index first_id = triangle_id_at(value.first);
        const Index second_id = triangle_id_at(value.second);
        return std::make_tuple(
            -value.score,
            std::min(first_id, second_id),
            std::max(first_id, second_id),
            std::array<Index, 4>{
                node_id_at(value.corners[0]),
                node_id_at(value.corners[1]),
                node_id_at(value.corners[2]),
                node_id_at(value.corners[3]),
            });
    };
    std::sort(candidates.begin(), candidates.end(), [&](const auto& a, const auto& b) {
        return stable_candidate(a) < stable_candidate(b);
    });
    std::set<Index> used;
    for (const auto& candidate : candidates) {
        if (used.count(candidate.first) || used.count(candidate.second)) {
            continue;
        }
        used.insert(candidate.first);
        used.insert(candidate.second);
        selected.push_back(candidate);
    }
    std::map<Index, std::vector<const RecombineCandidate*>> by_triangle;
    for (const auto& candidate : candidates) {
        by_triangle[candidate.first].push_back(&candidate);
        by_triangle[candidate.second].push_back(&candidate);
    }
    const auto key = [](const RecombineCandidate& value) {
        return std::make_tuple(value.first, value.second, value.shared.first, value.shared.second);
    };
    std::map<std::tuple<Index, Index, Index, Index>, RecombineCandidate> active;
    for (const auto& candidate : selected) {
        active[key(candidate)] = candidate;
    }
    std::vector<RecombineCandidate> queue = selected;
    for (std::size_t queue_index = 0; queue_index < queue.size(); ++queue_index) {
        const auto current = queue[queue_index];
        if (!active.count(key(current))) {
            continue;
        }
        const auto other = [](const RecombineCandidate& value, Index row) {
            return value.first == row ? value.second : value.first;
        };
        std::vector<const RecombineCandidate*> first_options;
        std::vector<const RecombineCandidate*> second_options;
        for (const auto* candidate : by_triangle[current.first]) {
            if (key(*candidate) != key(current) && !used.count(other(*candidate, current.first))) {
                first_options.push_back(candidate);
            }
        }
        for (const auto* candidate : by_triangle[current.second]) {
            if (key(*candidate) != key(current) && !used.count(other(*candidate, current.second))) {
                second_options.push_back(candidate);
            }
        }
        struct Exchange {
            const RecombineCandidate* first;
            const RecombineCandidate* second;
            Index first_other;
            Index second_other;
        };
        std::vector<Exchange> possible;
        bool stop = false;
        for (const auto* first : first_options) {
            const Index first_other = other(*first, current.first);
            for (const auto* second : second_options) {
                if (exchange_work >= max_exchange_work) {
                    exchange_truncated = true;
                    stop = true;
                    break;
                }
                ++exchange_work;
                const Index second_other = other(*second, current.second);
                if (first_other != second_other && first != second) {
                    possible.push_back({first, second, first_other, second_other});
                }
            }
            if (stop) {
                break;
            }
        }
        if (stop) {
            break;
        }
        if (possible.empty()) {
            continue;
        }
        const auto exchange_key = [&](const Exchange& value) {
            std::array<Index, 4> ids{
                triangle_id_at(current.first),
                triangle_id_at(current.second),
                triangle_id_at(value.first_other),
                triangle_id_at(value.second_other),
            };
            std::sort(ids.begin(), ids.end());
            return std::make_pair(-(value.first->score + value.second->score), ids);
        };
        const auto chosen = *std::min_element(possible.begin(), possible.end(), [&](const auto& a, const auto& b) {
            return exchange_key(a) < exchange_key(b);
        });
        active.erase(key(current));
        active[key(*chosen.first)] = *chosen.first;
        active[key(*chosen.second)] = *chosen.second;
        used.insert(chosen.first_other);
        used.insert(chosen.second_other);
        queue.push_back(*chosen.first);
        queue.push_back(*chosen.second);
        ++exchange_count;
    }
    selected.clear();
    for (const auto& item : active) {
        selected.push_back(item.second);
    }
    std::sort(selected.begin(), selected.end(), [&](const auto& a, const auto& b) {
        const auto stable = [&](const RecombineCandidate& value) {
            const Index first_id = triangle_id_at(value.first);
            const Index second_id = triangle_id_at(value.second);
            return std::make_tuple(
                std::min(first_id, second_id),
                std::max(first_id, second_id),
                std::array<Index, 4>{
                    node_id_at(value.corners[0]),
                    node_id_at(value.corners[1]),
                    node_id_at(value.corners[2]),
                    node_id_at(value.corners[3]),
                });
        };
        return stable(a) < stable(b);
    });
}

template<class CellAt>
void element_quality(const std::vector<Point3>& points, Index cell_count,
                     CellAt cell_at, int corners, std::vector<QuadMetrics>& values) {
    values.reserve(static_cast<std::size_t>(cell_count));
    for (Index row = 0; row < cell_count; ++row) {
        if (corners == 3) {
            std::array<Index, 3> cell{
                cell_at(row, 0),
                cell_at(row, 1),
                cell_at(row, 2),
            };
            if (*std::min_element(cell.begin(), cell.end()) < 0 ||
                *std::max_element(cell.begin(), cell.end()) >= static_cast<Index>(points.size())) {
                throw std::runtime_error("triangle quality connectivity is invalid");
            }
            values.push_back(triangle_metrics(points, cell));
        } else {
            std::array<Index, 4> cell{
                cell_at(row, 0),
                cell_at(row, 1),
                cell_at(row, 2),
                cell_at(row, 3),
            };
            if (*std::min_element(cell.begin(), cell.end()) < 0 ||
                *std::max_element(cell.begin(), cell.end()) >= static_cast<Index>(points.size())) {
                throw std::runtime_error("quadrilateral quality connectivity is invalid");
            }
            values.push_back(quad_metrics(points, cell));
        }
    }
}

}  // namespace anymesher_quality_native
