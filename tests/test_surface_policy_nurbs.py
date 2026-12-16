"""Element policy dispatch keeps the owner-bound material proof."""
import pytest

from anygeometry import to_dict
from anymesher import generate_hybrid_mesh_result
from test_qf_nurbs_s0_characterisation import nurbs_patch
from test_qf_nurbs_s2_route import request


@pytest.mark.parametrize("policy,triangle", [
    ("all-quad", False), ("triangle-only", False), ("quad-first", True),
])
def test_material_element_policy(policy, triangle):
    model, face = nurbs_patch(triangle=triangle)
    before = to_dict(model)
    result = generate_hybrid_mesh_result(model, element_policy=policy, **request())
    assert to_dict(model) == before
    mesh = result.mesh
    record = mesh.hybrid_diagnostics["element_policy"]["faces"][face]
    assert record["quads"] == len(mesh.quads)
    assert record["triangles"] == len(mesh.tris)
    if policy == "all-quad":
        assert not mesh.tris and mesh.quads
        assert record["method"] == "parametric-tensor"
    elif policy == "triangle-only":
        assert not mesh.quads and mesh.tris
        assert record["method"] == "native-triangles"
    else:
        assert mesh.tris or mesh.quads
        assert record["method"] == "constrained-recombination"


@pytest.mark.parametrize("policy", ["all-quad", "triangle-only", "quad-first"])
def test_quadratic_material_never_reuses_linear_proof(policy, monkeypatch):
    # Exercise the legacy provider contract even after upgrading geometry.
    import importlib.util
    from anymesher import MeshError
    find = importlib.util.find_spec
    def legacy(name, *args, **kwargs):
        if name == "anygeometry._quadratic_source_cells":
            return None
        return find(name, *args, **kwargs)
    monkeypatch.setattr(importlib.util, "find_spec", legacy)
    from nurbs_patch_fixtures import patch_model
    model, _ = patch_model("bump_mild")
    before = to_dict(model)
    with pytest.raises(MeshError, match="T6/Q8 material cells require owner proof"):
        generate_hybrid_mesh_result(model, element_policy=policy, **request(order="quadratic"))
    assert to_dict(model) == before
