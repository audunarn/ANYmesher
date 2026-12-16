"""Owner projections for quadratic shell promotion."""
import numpy as np
import pytest
from anygeometry import to_dict
from anymesher import generate_hybrid_mesh_result
from anymesher.errors import MeshError
from anymesher.quad.domain import ConicalQuadDomain, CylindricalQuadDomain
from test_curved_native_qualification import _model_face


CORNER = "quad-first:quadratic-corner-projection"
MIDSIDE = "quad-first:quadratic-midside-projection"


def _generate(model, callback):
    return generate_hybrid_mesh_result(
        model, target_size=.32, order="quadratic", element_policy="all-quad",
        cancellation_check=callback,
    ).mesh


@pytest.mark.parametrize("kind,domain", [
    ("cone", ConicalQuadDomain), ("cylinder", CylindricalQuadDomain),
])
def test_owner_batches_match_single_points(kind, domain, monkeypatch):
    model, face, _ = _model_face(kind)
    model.add_sheet((face,))
    original = domain.project_many
    sizes = {CORNER: [], MIDSIDE: []}
    stages = []
    scalar = False

    def project(self, points):
        if stages and stages[-1] in sizes:
            stage = stages.pop()
            sizes[stage].append(len(points))
            if scalar:
                return tuple(original(self, [p])[0] for p in points)
        return original(self, points)

    monkeypatch.setattr(domain, "project_many", project)
    mesh = _generate(model, stages.append)
    report = mesh.hybrid_diagnostics["quadratic_promotion"]
    assert sum(sizes[MIDSIDE]) == report["unique_midsides"] - report["exact_boundary_midsides"]
    for groups in sizes.values():
        assert 1 < max(groups) <= 32
    scalar = True
    reference = _generate(model, stages.append)
    assert mesh.quads == reference.quads
    assert mesh.nodes.keys() == reference.nodes.keys()
    for node in mesh.nodes:
        np.testing.assert_array_equal(mesh.nodes[node], reference.nodes[node])
    for key in ("quadratic_promotion", "high_order_geometry"):
        assert mesh.hybrid_diagnostics[key] == reference.hybrid_diagnostics[key]


@pytest.mark.parametrize("stage", [CORNER, MIDSIDE])
def test_projection_cancellation(stage):
    model, face, _ = _model_face("cone")
    model.add_sheet((face,))
    before = to_dict(model)

    def cancel(current):
        if current == stage:
            raise RuntimeError("cancel projection")

    with pytest.raises(RuntimeError, match="cancel projection"):
        _generate(model, cancel)
    assert before == to_dict(model)


def test_stale_projection_refused():
    model, face, _ = _model_face("cone")
    model.add_sheet((face,))

    def mutate(current):
        if current == MIDSIDE:
            model.add_point(8., 9., 10.)

    with pytest.raises(MeshError, match="source geometry changed"):
        _generate(model, mutate)
