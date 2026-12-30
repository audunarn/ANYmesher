#include <anymesher/mesh.hpp>
#include <anymesher/mapped.hpp>
#include <anymesher/finite_hull_predicates.hpp>
#include <anymesher/ghost_seed.hpp>
#include <anymesher/quality_operations.hpp>
#include <anymesher/surface_operations.hpp>

#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using namespace anymesher;

void require(bool condition) {
    if (!condition) throw std::runtime_error("core contract failed");
}

template<class Work>
void refuses(ErrorCode code, Work work) {
    try {
        work();
    } catch (const MeshError& error) {
        require(error.code == code);
        return;
    }
    throw std::runtime_error("expected a mesh error");
}

void storage() {
    std::vector<Node> points{
        {90, {0, 0, 0}}, {3, {1, 0, 0}}, {11, {0, 1, 0}}, {55, {1, 1, 0}},
        {70, {2, 0, 0}}, {88, {0, 0, 0}}, {7, {0, 0, 1}}, {12, {1, 0, 1}},
    };
    std::vector<ElementInput> cells{
        {78, Kind::tri3, {90, 3, 11}}, {4, Kind::quad4, {11, 3, 70, 55}},
        {99, Kind::beam3, {90, 88, 7}}, {8, Kind::beam2, {7, 12}},
    };
    Mesh mesh(points, cells);
    points[0].xyz[0] = 10;
    cells[0].nodes[0] = 11;
    require(mesh.nodes()[0].xyz[0] == 0 && mesh.node_row(88) == 5);
    require(mesh.element_row(4) == 1 && mesh.elements()[2].first == 7);
    require(mesh.connectivity() == std::vector<std::size_t>{0, 1, 2, 2, 1, 4, 3, 0, 5, 6, 6, 7});
    const auto edges = mesh.shell_edges();
    require(edges.size() == 6 && edges.at({3, 11}).left == 78 && edges.at({3, 11}).right == 4);
    require(edges.at({3, 90}).right == -1);

    Mesh high(points, {{8, Kind::quad8, {90, 3, 55, 11, 70, 88, 7, 12}},
                       {5, Kind::tri6, {3, 90, 12, 70, 7, 88}}});
    require(high.shell_edges().at({3, 90}).right == 5);
    require(high.elements().back().first == 8 && high.connectivity().back() == 5);
    refuses(ErrorCode::invalid_connectivity, [&] { Mesh bad(points, cells); });
    refuses(ErrorCode::invalid_connectivity, [&] { Mesh bad(points, {{2, Kind::tri6, {90, 3, 11}}}); });
    refuses(ErrorCode::missing_node, [&] { Mesh bad(points, {{2, Kind::beam2, {90, 9}}}); });
    refuses(ErrorCode::duplicate_id, [&] {
        Mesh bad(points, {{3, Kind::beam2, {90, 3}}, {3, Kind::tri3, {90, 3, 11}}});
    });
    refuses(ErrorCode::duplicate_id, [&] { Mesh bad({points[0], points[0]}, {}); });
    refuses(ErrorCode::invalid_id, [] { Mesh bad({{-1, {}}}, {}); });
    points[0].xyz[1] = std::numeric_limits<double>::infinity();
    refuses(ErrorCode::invalid_coordinate, [&] { Mesh bad(points, {}); });
}

void compatibility() {
    const Triangle rows[] = {{0, 1, 2}, {1, 0, 3}, {0, 1, 4}, {-1, 2, 3}};
    auto read = [&](std::size_t row) { return rows[row]; };
    const auto edges = triangle_adjacency(2, read);
    require(edges.size() == 5 && edges.begin()->first == Edge{0, 1});
    require(edges.begin()->second.left == 0 && edges.begin()->second.right == 1);
    refuses(ErrorCode::nonmanifold, [&] { triangle_adjacency(3, read); });
    refuses(ErrorCode::invalid_connectivity, [&] { triangle_adjacency(4, read); });
    auto point = [](Id i) { return std::array<double, 2>{double(i == 1), double(i == 2)}; };
    require(orient2d_many(3, 1, point, read).at(0) == 1);
    refuses(ErrorCode::missing_node, [&] { orient2d_many(3, 2, point, read); });
}

void cancellation() {
    bool stop = false;
    Cancellation cancel{[](void* flag) { return *static_cast<bool*>(flag); }, &stop};
    auto read = [&](std::size_t) { stop = true; return Triangle{0, 1, 2}; };
    Adjacency published{{{11, 12}, {77, -1}}};
    refuses(ErrorCode::cancelled, [&] { published = triangle_adjacency(1, read, cancel); });
    require(published.size() == 1 && published.at({11, 12}).left == 77);
    refuses(ErrorCode::cancelled, [&] { Mesh bad({}, {}, cancel); });
    stop = false;
    std::size_t reads = 0;
    auto point = [](Id) { return std::array<double, 2>{}; };
    refuses(ErrorCode::cancelled, [&] {
        orient2d_many(3, 4097, point, [&](std::size_t row) {
            ++reads;
            return read(row);
        }, cancel);
    });
    require(reads == 4096);
}

void interrupted_surface_work() {
    using namespace anymesher_native_v2;
    std::vector<double> values{1.0, 3.0};
    int iterations = 0;
    bool invalid = false, interrupted = false;
    gradation_limit(1, [](Index, int i) { return Index(i); },
                    [](Index i, int) { return double(i); }, 2.0, 3, [] { return true; },
                    values, iterations, invalid, interrupted);
    require(interrupted && !invalid && values[1] == 3.0);
}

void mapped_contracts() {
    using namespace anymesher::mapped;
    const Boundary square{
        {{0, 0, 0}, {.5, 0, 0}, {1, 0, 0}},
        {{1, 0, 0}, {1, .5, 0}, {1, 1, 0}},
        {{0, 1, 0}, {.5, 1, 0}, {1, 1, 0}},
        {{0, 0, 0}, {0, .5, 0}, {0, 1, 0}}};
    const Stations axes{{0, .5, 1}, {0, .5, 1}};
    const auto xyz = coons_grid(square, axes);
    std::vector<anymesher_quality_native::Point3> points;
    require(xyz.size() == 27);
    for (std::size_t i = 0; i < 9; ++i) {
        require(xyz[3*i] == (i / 3) * .5 && xyz[3*i+1] == (i % 3) * .5 && xyz[3*i+2] == 0);
        points.push_back({xyz[3*i], xyz[3*i+1], xyz[3*i+2]});
    }
    const Layout q8(3, 3, 2);
    require(q8.offsets(0, 1) == std::vector<Row>{0, 6, 8, 2, 3, 7, 5, 1});
    require(corner_quality(q8, points, 0).area == 1);
    const Layout q4(2, 2050, 1);
    require(q4.offsets(0, 2048).size() == 8192);
    require(q4.offsets(2048, 1) == std::vector<Row>{2048, 4098, 4099, 2049});
    require(cumulative_demand({2, 0, 1}, {4, 1, 1}) == std::vector<double>{0, .5, .5, 1.5});
    refuses(ErrorCode::invalid_connectivity, [&] { q4.offsets(0, 2049); });
    refuses(ErrorCode::invalid_connectivity, [&] { q8.offsets(1, 1); });
    refuses(ErrorCode::invalid_connectivity, [] { Layout invalid(4, 3, 2); });
    refuses(ErrorCode::invalid_connectivity, [&] { corner_quality(q8, {}, 0); });
    refuses(ErrorCode::invalid_coordinate, [] { cumulative_demand({1}, {0}); });
    refuses(ErrorCode::invalid_coordinate, [&] {
        auto bad = axes;
        bad.u[1] = std::numeric_limits<double>::quiet_NaN();
        coons_grid(square, bad);
    });
    refuses(ErrorCode::invalid_connectivity, [&] {
        auto bad = square;
        bad.c.front()[1] = 2;
        coons_grid(bad, axes);
    });
    bool overflow = false;
    try {
        Layout invalid(std::numeric_limits<std::size_t>::max(), 2, 1);
    } catch (const std::length_error&) {
        overflow = true;
    }
    require(overflow);
    Cancellation stop{[](void*) { return true; }, nullptr};
    refuses(ErrorCode::cancelled, [&] { coons_grid(square, axes, stop); });
    refuses(ErrorCode::cancelled, [&] { cumulative_demand({1}, {1}, stop); });
    refuses(ErrorCode::cancelled, [&] { q8.offsets(0, 1, stop); });
}

void extracted_kernels() {
    require(anymesher_native::robust_orient({0, 0}, {1, 0}, {0, 1}) > 0);
    require(anymesher_fhs::orient_sign(0, 0, 1, 0, 0, 1) == 1);
    require(anymesher_quality_native::quad_metrics(
        {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}}, {0, 1, 2, 3}).area == 1);
    using Row = anymesher_native_v2::Triangle;
    std::vector<Row> cells{{0, 2, 3}, {0, 1, 2}}, removed, added;
    const auto lookup = anymesher_native_v2::T3RowLookup::build(
        cells, nullptr, nullptr, removed, added, [] {});
    require(lookup.at(cells[0]) == 0 && lookup.at(cells[1]) == 1);
}
}  // namespace

int main() {
    storage();
    compatibility();
    cancellation();
    interrupted_surface_work();
    mapped_contracts();
    extracted_kernels();
}
