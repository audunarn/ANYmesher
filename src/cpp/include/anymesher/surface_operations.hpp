#pragma once

#include <anymesher/t3_storage.hpp>
#include <functional>

namespace anymesher_native_v2 {

// Internal operations on validated, private working data. The host owns
// scratch buffers and discards them on interruption or refusal. Keep each
// poll and adaptive fallback at the same point in traversal as the binding.
constexpr std::size_t kSignalCheckInterval = 4096;
struct SignalInterrupted {};

template<class EdgeAt, class PointAt, class TensorAt, class Stop>
void metric_lengths(Index point_count, Index edge_count, EdgeAt edge_at, PointAt point_at,
                    TensorAt tensor_at, Stop stop_requested, std::vector<double>& values,
                    bool& invalid, bool& interrupted) {
    for (Index row = 0; row < edge_count; ++row) {
      if (row > 0 && static_cast<std::size_t>(row) % kSignalCheckInterval == 0 && stop_requested()) {
          interrupted = true;
          break;
      }
      const Index first = edge_at(row, 0);
      const Index second = edge_at(row, 1);
      if (first < 0 || second < 0 || first >= point_count || second >= point_count) {
          invalid = true;
          break;
      }
      const double dx = point_at(second, 0) - point_at(first, 0);
      const double dy = point_at(second, 1) - point_at(first, 1);
      const double m00 = 0.5 * (tensor_at(first, 0) + tensor_at(second, 0));
      const double m01 = 0.5 * (tensor_at(first, 1) + tensor_at(second, 1));
      const double m11 = 0.5 * (tensor_at(first, 2) + tensor_at(second, 2));
      values[static_cast<std::size_t>(row)] = std::sqrt(std::max(0.0, dx * dx * m00 + 2.0 * dx * dy * m01 + dy * dy * m11));
    }
}

template<class EdgeAt, class PointAt, class Stop>
void gradation_limit(Index edge_count, EdgeAt edge_at, PointAt point_at,
                     double growth, int max_iterations, Stop stop_requested,
                     std::vector<double>& values, int& iterations, bool& invalid, bool& interrupted) {
    std::size_t work = 0;
    for (iterations = 1; iterations <= max_iterations; ++iterations) {
      bool changed = false;
      for (Index row = 0; row < edge_count; ++row, ++work) {
          if (work % kSignalCheckInterval == 0 && stop_requested()) {
              interrupted = true;
              break;
          }
          const Index first = edge_at(row, 0);
          const Index second = edge_at(row, 1);
          if (first < 0 || second < 0 || first >= static_cast<Index>(values.size()) || second >= static_cast<Index>(values.size())) {
              invalid = true;
              break;
          }
          const double dx = point_at(second, 0) - point_at(first, 0);
          const double dy = point_at(second, 1) - point_at(first, 1);
          const double maximum_delta = (growth - 1.0) * std::hypot(dx, dy);
          if (values[second] > values[first] + maximum_delta) {
              values[second] = values[first] + maximum_delta;
              changed = true;
          }
          if (values[first] > values[second] + maximum_delta) {
              values[first] = values[second] + maximum_delta;
              changed = true;
          }
      }
      if (invalid || interrupted || !changed) {
          break;
      }
    }
}

template<class Orient, class Stop>
void insert_t3(std::vector<Point>& points, const std::vector<Triangle>& triangles,
               const std::set<Edge>& protected_edges, const T3IncidenceSnapshot* snapshot,
               const Point& candidate, Orient containment_orient, Stop stop_requested,
               std::vector<Triangle>& result, std::size_t& removed_count, std::size_t& added_count) {
    if (stop_requested()) throw SignalInterrupted{};
    double scale = 1.0;
    double minimum_x = points.empty() ? 0.0 : points.front()[0];
    double maximum_x = minimum_x;
    double minimum_y = points.empty() ? 0.0 : points.front()[1];
    double maximum_y = minimum_y;
    std::size_t work = 0;
    for (const Point& point : points) {
        if (++work % kSignalCheckInterval == 0 && stop_requested()) {
            throw SignalInterrupted{};
        }
        minimum_x = std::min(minimum_x, point[0]);
        maximum_x = std::max(maximum_x, point[0]);
        minimum_y = std::min(minimum_y, point[1]);
        maximum_y = std::max(maximum_y, point[1]);
    }
    scale = std::max({maximum_x - minimum_x, maximum_y - minimum_y, 1.0});
    for (const Point& point : points) {
        if (++work % kSignalCheckInterval == 0 && stop_requested()) {
            throw SignalInterrupted{};
        }
        const double dx = point[0] - candidate[0];
        const double dy = point[1] - candidate[1];
        if (std::sqrt(dx * dx + dy * dy) <=
            64.0 * std::numeric_limits<double>::epsilon() * scale) {
            throw GeometryLimited("frontal candidate duplicates an existing point");
        }
    }
    const long double tolerance = 64.0L * std::numeric_limits<double>::epsilon() * scale;
    for (const Edge& value : protected_edges) {
        if (++work % kSignalCheckInterval == 0 && stop_requested()) {
            throw SignalInterrupted{};
        }
        const Point& first = points[static_cast<std::size_t>(value.first)];
        const Point& second = points[static_cast<std::size_t>(value.second)];
        if (std::abs(orient(first, second, candidate)) <= tolerance * std::max(1.0, std::hypot(second[0] - first[0], second[1] - first[1])) &&
            candidate[0] >= std::min(first[0], second[0]) - tolerance && candidate[0] <= std::max(first[0], second[0]) + tolerance &&
            candidate[1] >= std::min(first[1], second[1]) - tolerance && candidate[1] <= std::max(first[1], second[1]) + tolerance) {
            throw GeometryLimited("frontal candidate encroaches an unsplittable protected edge");
        }
    }
    std::vector<std::size_t> bad_triangles;
    for (std::size_t row = 0; row < triangles.size(); ++row) {
        if (++work % kSignalCheckInterval == 0 && stop_requested()) {
            throw SignalInterrupted{};
        }
        const Triangle& triangle = triangles[row];
        if (in_circle(points[triangle[0]], points[triangle[1]], points[triangle[2]], candidate) > tolerance * tolerance) {
            bad_triangles.push_back(row);
        }
    }
    std::size_t seed = triangles.size();
    for (const std::size_t row : bad_triangles) {
        if (++work % kSignalCheckInterval == 0 && stop_requested()) {
            throw SignalInterrupted{};
        }
        const Triangle& triangle = triangles[row];
        if (containment_orient(points[triangle[0]], points[triangle[1]], candidate) >= -tolerance &&
            containment_orient(points[triangle[1]], points[triangle[2]], candidate) >= -tolerance &&
            containment_orient(points[triangle[2]], points[triangle[0]], candidate) >= -tolerance) {
            seed = row;
            break;
        }
    }
    std::vector<std::size_t> cavity;
    if (seed == triangles.size()) {
        for (std::size_t row = 0; row < triangles.size(); ++row) {
            if (++work % kSignalCheckInterval == 0 && stop_requested()) {
                throw SignalInterrupted{};
            }
            const Triangle& triangle = triangles[row];
            if (containment_orient(points[triangle[0]], points[triangle[1]], candidate) >= -tolerance &&
                containment_orient(points[triangle[1]], points[triangle[2]], candidate) >= -tolerance &&
                containment_orient(points[triangle[2]], points[triangle[0]], candidate) >= -tolerance) {
                cavity.push_back(row);
                break;
            }
        }
    } else {
        std::map<Edge, std::vector<std::size_t>> edge_rows;
        for (const std::size_t row : bad_triangles) {
            if (++work % kSignalCheckInterval == 0 && stop_requested()) {
                throw SignalInterrupted{};
            }
            const Triangle& triangle = triangles[row];
            if (snapshot == nullptr) {
                for (int index = 0; index < 3; ++index) {
                    edge_rows[edge(triangle[index], triangle[(index + 1) % 3])].push_back(row);
                }
            }
        }
        std::set<std::size_t> selected{seed};
        std::vector<std::size_t> frontier{seed};
        for (std::size_t cursor = 0; cursor < frontier.size(); ++cursor) {
            if (++work % kSignalCheckInterval == 0 && stop_requested()) {
                throw SignalInterrupted{};
            }
            const Triangle& triangle = triangles[frontier[cursor]];
            std::set<std::size_t> adjacent;
            for (int index = 0; index < 3; ++index) {
                const Edge key = edge(triangle[index], triangle[(index + 1) % 3]);
                if (snapshot == nullptr) {
                    const auto& rows = edge_rows[key];
                    adjacent.insert(rows.begin(), rows.end());
                } else {
                    const auto found = snapshot->edge_cells.find(key);
                    if (found == snapshot->edge_cells.end()) throw std::runtime_error("mutable T3 incidence snapshot lost an edge");
                    for (const Triangle& cell : *found->second) {
                        const std::size_t row = snapshot->row_by_cell.at(cell);
                        if (std::binary_search(bad_triangles.begin(), bad_triangles.end(), row)) adjacent.insert(row);
                    }
                }
            }
            for (const std::size_t row : adjacent) {
                if (selected.insert(row).second) frontier.push_back(row);
            }
        }
        cavity.assign(selected.begin(), selected.end());
    }
    if (cavity.empty()) {
            throw GeometryLimited("frontal candidate lies outside the mutable triangulation");
    }
    std::set<std::size_t> removed(cavity.begin(), cavity.end());
    std::map<Edge, int> counts;
    for (std::size_t row : cavity) {
        if (++work % kSignalCheckInterval == 0 && stop_requested()) {
            throw SignalInterrupted{};
        }
        const Triangle& triangle = triangles[row];
        for (int index = 0; index < 3; ++index) {
            ++counts[edge(triangle[index], triangle[(index + 1) % 3])];
        }
    }
    for (const auto& item : counts) {
        if (++work % kSignalCheckInterval == 0 && stop_requested()) {
            throw SignalInterrupted{};
        }
        if (item.second == 2 && protected_edges.count(item.first) != 0) {
            throw GeometryLimited("frontal cavity would remove an unsplittable protected edge");
        }
    }
    points.push_back(candidate);
    const Index inserted = static_cast<Index>(points.size() - 1);
    for (std::size_t row = 0; row < triangles.size(); ++row) {
        if (++work % kSignalCheckInterval == 0 && stop_requested()) {
            throw SignalInterrupted{};
        }
        if (removed.count(row) == 0) {
            result.push_back(triangles[row]);
        }
    }
    for (const auto& item : counts) {
        if (++work % kSignalCheckInterval == 0 && stop_requested()) {
            throw SignalInterrupted{};
        }
        if (item.second == 1) {
            Triangle value = canonical({item.first.first, item.first.second, inserted}, points);
            if (orient(points[value[0]], points[value[1]], points[value[2]]) <= 0.0L) {
                throw GeometryLimited("frontal insertion creates a non-positive triangle");
            }
            result.push_back(value);
            ++added_count;
        }
    }
    std::sort(result.begin(), result.end(), [&](const Triangle& a, const Triangle& b) {
        if (++work % kSignalCheckInterval == 0 && stop_requested()) throw SignalInterrupted{};
        return a < b;
    });
    result.erase(std::unique(result.begin(), result.end(), [&](const Triangle& a, const Triangle& b) {
        if (++work % kSignalCheckInterval == 0 && stop_requested()) throw SignalInterrupted{};
        return a == b;
    }), result.end());
    removed_count = cavity.size();
}

template<class Orient, class Stop>
void local_edge_flip(const std::vector<Point>& points, std::vector<Triangle>& triangles,
                     const std::vector<Metric2>& metrics, const std::set<Edge>& protected_edges,
                     long long flip_limit, Orient adaptive_orient, Stop stop_requested,
                     std::size_t& flip_count, std::size_t& queue_visits,
                     bool& converged, bool& interrupted) {
    const auto triangle_quality = [&](const Triangle& triangle) {
        const auto& first = points[static_cast<std::size_t>(triangle[0])];
        const auto& second = points[static_cast<std::size_t>(triangle[1])];
        const auto& third = points[static_cast<std::size_t>(triangle[2])];
        return flip_mean_ratio(
            points,
            metrics,
            triangle,
            std::fabs(adaptive_orient(first, second, third)));
    };
    std::map<Edge, std::set<std::size_t>> incidence;
    for (std::size_t row = 0; row < triangles.size(); ++row) {
        for (const Edge& edge : flip_triangle_edges(triangles[row])) incidence[edge].insert(row);
        if ((row + 1) % kSignalCheckInterval == 0 && stop_requested()) {
            interrupted = true;
            break;
        }
    }
    std::priority_queue<Edge, std::vector<Edge>, std::greater<Edge>> queue;
    std::set<Edge> queued;
    const auto enqueue = [&](const Edge& edge) {
        const auto found = incidence.find(edge);
        if (protected_edges.find(edge) == protected_edges.end() &&
            found != incidence.end() && found->second.size() == 2 &&
            queued.insert(edge).second) {
            queue.push(edge);
        }
    };
    if (!interrupted) for (const auto& item : incidence) enqueue(item.first);
    while (!interrupted && !queue.empty()) {
        if (flip_count >= static_cast<std::size_t>(flip_limit)) {
            converged = false;
            break;
        }
        const Edge edge = queue.top();
        queue.pop();
        queued.erase(edge);
        ++queue_visits;
        if (queue_visits % kSignalCheckInterval == 0 && stop_requested()) {
            interrupted = true;
            break;
        }
        const auto found = incidence.find(edge);
        if (protected_edges.find(edge) != protected_edges.end() ||
            found == incidence.end() || found->second.size() != 2) continue;
        auto attached_iterator = found->second.begin();
        const std::size_t first_row = *attached_iterator++;
        const std::size_t second_row = *attached_iterator;
        const Triangle first = triangles[first_row];
        const Triangle second = triangles[second_row];
        Index c = -1;
        Index d = -1;
        for (const Index node : first) if (node != edge.first && node != edge.second) c = node;
        for (const Index node : second) if (node != edge.first && node != edge.second) d = node;
        if (c < 0 || d < 0 || c == d) continue;
        const auto& a_point = points[static_cast<std::size_t>(edge.first)];
        const auto& b_point = points[static_cast<std::size_t>(edge.second)];
        const auto& c_point = points[static_cast<std::size_t>(c)];
        const auto& d_point = points[static_cast<std::size_t>(d)];
        if (adaptive_orient(a_point, b_point, c_point) *
                adaptive_orient(a_point, b_point, d_point) >= 0.0L ||
            adaptive_orient(c_point, d_point, a_point) *
                adaptive_orient(c_point, d_point, b_point) >= 0.0L) continue;
        const Edge replacement_edge = flip_edge(c, d);
        const auto replacement_found = incidence.find(replacement_edge);
        if (replacement_found != incidence.end()) {
            bool outside_attached = false;
            for (const std::size_t row : replacement_found->second) {
                if (row != first_row && row != second_row) outside_attached = true;
            }
            if (outside_attached) continue;
        }
        Triangle first_candidate{c, d, edge.first};
        Triangle second_candidate{d, c, edge.second};
        if (adaptive_orient(points[first_candidate[0]], points[first_candidate[1]], points[first_candidate[2]]) < 0.0L) {
            std::swap(first_candidate[1], first_candidate[2]);
        }
        if (adaptive_orient(points[second_candidate[0]], points[second_candidate[1]], points[second_candidate[2]]) < 0.0L) {
            std::swap(second_candidate[1], second_candidate[2]);
        }
        std::array<Triangle, 2> candidates{first_candidate, second_candidate};
        std::sort(candidates.begin(), candidates.end());
        const double current_quality = std::min(
            triangle_quality(first), triangle_quality(second));
        const double candidate_quality = std::min(
            triangle_quality(candidates[0]), triangle_quality(candidates[1]));
        if (candidate_quality <= current_quality) continue;

        std::set<Edge> old_edges;
        for (const Edge& old_edge : flip_triangle_edges(first)) old_edges.insert(old_edge);
        for (const Edge& old_edge : flip_triangle_edges(second)) old_edges.insert(old_edge);
        for (const Edge& old_edge : old_edges) {
            auto& rows = incidence[old_edge];
            rows.erase(first_row);
            rows.erase(second_row);
            if (rows.empty()) incidence.erase(old_edge);
        }
        triangles[first_row] = candidates[0];
        triangles[second_row] = candidates[1];
        std::set<Edge> new_edges;
        for (const Edge& new_edge : flip_triangle_edges(candidates[0])) new_edges.insert(new_edge);
        for (const Edge& new_edge : flip_triangle_edges(candidates[1])) new_edges.insert(new_edge);
        for (const Edge& new_edge : new_edges) {
            auto& rows = incidence[new_edge];
            const auto first_edges = flip_triangle_edges(candidates[0]);
            const auto second_edges = flip_triangle_edges(candidates[1]);
            if (std::find(first_edges.begin(), first_edges.end(), new_edge) != first_edges.end()) rows.insert(first_row);
            if (std::find(second_edges.begin(), second_edges.end(), new_edge) != second_edges.end()) rows.insert(second_row);
        }
        ++flip_count;
        old_edges.insert(new_edges.begin(), new_edges.end());
        for (const Edge& affected : old_edges) enqueue(affected);
    }
}

template<class Orient, class Stop>
void constrained_smoothing(std::vector<Point>& points, const std::vector<Metric2>& metrics,
        const std::vector<SmoothCell>& cells, const std::vector<std::set<Index>>& neighbors,
        const std::vector<std::set<std::size_t>>& incident_cells, const std::set<Index>& fixed,
        int iteration_limit, double relaxation, Orient adaptive_orient, Stop stop_requested,
        std::size_t& accepted, std::size_t& rejected, std::set<Index>& moved,
        int& iterations_run, bool& converged) {
    const auto point_count = points.size();
    std::size_t work = 0;
    for (int iteration = 0; iteration < iteration_limit; ++iteration) {
        std::size_t accepted_this_iteration = 0;
        for (std::size_t node = 0; node < point_count; ++node) {
            if (++work % kSignalCheckInterval == 0 && stop_requested()) {
                throw SignalInterrupted{};
            }
            if (fixed.find(static_cast<Index>(node)) != fixed.end() || neighbors[node].empty()) continue;
            double system00 = 0.0;
            double system01 = 0.0;
            double system10 = 0.0;
            double system11 = 0.0;
            double right0 = 0.0;
            double right1 = 0.0;
            for (const Index other_index : neighbors[node]) {
                if (++work % kSignalCheckInterval == 0 && stop_requested()) {
                    throw SignalInterrupted{};
                }
                const std::size_t other = static_cast<std::size_t>(other_index);
                const double m00 = 0.5 * (metrics[node][0] + metrics[other][0]);
                const double m01 = 0.5 * (metrics[node][1] + metrics[other][1]);
                const double m10 = 0.5 * (metrics[node][2] + metrics[other][2]);
                const double m11 = 0.5 * (metrics[node][3] + metrics[other][3]);
                system00 += m00;
                system01 += m01;
                system10 += m10;
                system11 += m11;
                right0 += m00 * points[other][0] + m01 * points[other][1];
                right1 += m10 * points[other][0] + m11 * points[other][1];
            }
            const double determinant = system00 * system11 - system01 * system10;
            Point target{};
            if (determinant == 0.0 || !std::isfinite(determinant)) {
                for (const Index other : neighbors[node]) {
                    target[0] += points[static_cast<std::size_t>(other)][0];
                    target[1] += points[static_cast<std::size_t>(other)][1];
                }
                target[0] /= static_cast<double>(neighbors[node].size());
                target[1] /= static_cast<double>(neighbors[node].size());
            } else {
                target[0] = (right0 * system11 - system01 * right1) / determinant;
                target[1] = (system00 * right1 - right0 * system10) / determinant;
            }
            const Point previous = points[node];
            const Point candidate{
                previous[0] + relaxation * (target[0] - previous[0]),
                previous[1] + relaxation * (target[1] - previous[1])};
            if (candidate == previous) continue;
            points[node] = candidate;
            bool valid = true;
            for (const std::size_t cell_number : incident_cells[node]) {
                const SmoothCell& cell = cells[cell_number];
                for (int column = 0; column < cell.size; ++column) {
                    if (++work % kSignalCheckInterval == 0 && stop_requested()) {
                        throw SignalInterrupted{};
                    }
                    const Index prior = cell.nodes[static_cast<std::size_t>((column + cell.size - 1) % cell.size)];
                    const Index current = cell.nodes[static_cast<std::size_t>(column)];
                    const Index next = cell.nodes[static_cast<std::size_t>((column + 1) % cell.size)];
                    if (static_cast<long double>(cell.sign) *
                            adaptive_orient(points[prior], points[current], points[next]) <= 0.0L) {
                        valid = false;
                        break;
                    }
                }
                if (!valid) break;
            }
            if (!valid) {
                points[node] = previous;
                ++rejected;
                continue;
            }
            ++accepted;
            ++accepted_this_iteration;
            moved.insert(static_cast<Index>(node));
        }
        iterations_run = iteration + 1;
        if (accepted_this_iteration == 0) {
            converged = true;
            break;
        }
    }
}

}  // namespace anymesher_native_v2
