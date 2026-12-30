#pragma once

#include <anymesher/topology.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <map>
#include <vector>

namespace anymesher {

struct Node {
    Id id;
    std::array<double, 3> xyz;
};

enum class Kind { beam2, beam3, tri3, tri6, quad4, quad8 };

struct ElementInput {
    Id id;
    Kind kind;
    std::vector<Id> nodes;
};

struct Element {
    Id id;
    Kind kind;
    std::size_t first;
    std::size_t count;
};

inline std::size_t arity(Kind kind) {
    switch (kind) {
        case Kind::beam2: return 2;
        case Kind::beam3:
        case Kind::tri3: return 3;
        case Kind::tri6: return 6;
        case Kind::quad4: return 4;
        case Kind::quad8: return 8;
    }
    throw MeshError(ErrorCode::invalid_connectivity, "unknown element kind");
}

// Immutable after construction. Rows follow input order, independently of
// external ID magnitude. Connectivity contains node rows, never borrowed IDs
// or pointers. No partially constructed object escapes a failed operation.
class Mesh {
    using Index = std::map<Id, std::size_t>;
    std::vector<Node> nodes_;
    std::vector<Element> elements_;
    std::vector<std::size_t> connectivity_;
    Index node_index_;
    Index element_index_;

    static void register_id(Index& index, Id id, std::size_t row) {
        if (id < 0) throw MeshError(ErrorCode::invalid_id, "negative mesh ID");
        if (!index.emplace(id, row).second) {
            throw MeshError(ErrorCode::duplicate_id, "duplicate mesh ID");
        }
    }

public:
    Mesh(const std::vector<Node>& nodes, const std::vector<ElementInput>& elements,
         Cancellation cancel = {}) {
        cancel.check();
        nodes_.reserve(nodes.size());
        for (const auto& node : nodes) {
            cancel.poll(nodes_.size());
            register_id(node_index_, node.id, nodes_.size());
            for (double coordinate : node.xyz) {
                if (!std::isfinite(coordinate)) {
                    throw MeshError(ErrorCode::invalid_coordinate, "nonfinite node coordinate");
                }
            }
            nodes_.push_back(node);
        }
        cancel.check();
        elements_.reserve(elements.size());
        for (const auto& element : elements) {
            cancel.poll(elements_.size());
            register_id(element_index_, element.id, elements_.size());
            const auto first = connectivity_.size();
            if (element.nodes.size() != arity(element.kind)) {
                throw MeshError(ErrorCode::invalid_connectivity, "wrong element arity");
            }
            for (Id id : element.nodes) {
                const auto it = node_index_.find(id);
                if (it == node_index_.end()) {
                    throw MeshError(ErrorCode::missing_node, "element references a missing node");
                }
                for (auto i = first; i < connectivity_.size(); ++i) {
                    if (connectivity_[i] == it->second) {
                        throw MeshError(ErrorCode::invalid_connectivity, "repeated element node");
                    }
                }
                connectivity_.push_back(it->second);
            }
            elements_.push_back({element.id, element.kind, first, element.nodes.size()});
        }
        cancel.check();
    }

    Mesh(const Mesh&) = delete;
    Mesh& operator=(const Mesh&) = delete;
    Mesh(Mesh&&) = default;
    Mesh& operator=(Mesh&&) = delete;

    const std::vector<Node>& nodes() const noexcept { return nodes_; }
    const std::vector<Element>& elements() const noexcept { return elements_; }
    const std::vector<std::size_t>& connectivity() const noexcept { return connectivity_; }
    std::size_t node_row(Id id) const { return node_index_.at(id); }
    std::size_t element_row(Id id) const { return element_index_.at(id); }

    // Only corner identity is examined here. The caller still owns checks
    // on midside stations, geometric conformity and orientation.
    Adjacency shell_edges(Cancellation cancel = {}) const {
        cancel.check();
        Adjacency edges;
        for (std::size_t row = 0; row < elements_.size(); ++row) {
            cancel.poll(row);
            const auto& cell = elements_[row];
            if (cell.kind == Kind::beam2 || cell.kind == Kind::beam3) continue;
            const std::size_t n = cell.kind == Kind::tri3 || cell.kind == Kind::tri6 ? 3 : 4;
            auto corner = [&](std::size_t i) {
                return nodes_[connectivity_[cell.first + i]].id;
            };
            for (std::size_t j = 0; j < n; ++j) {
                if (!detail::add_edge(edges, corner(j), corner((j + 1) % n), cell.id)) {
                    throw MeshError(ErrorCode::nonmanifold, "nonmanifold shell edge");
                }
            }
        }
        cancel.check();
        return edges;
    }
};

}  // namespace anymesher
