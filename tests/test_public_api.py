"""The documented package namespace and example are executable contracts."""
from collections import Counter
from pathlib import Path
import re
import subprocess
import sys

import anygeometry as ag
import pytest

import anymesher as am
from anymesher.quad import QuadQualityRejected
from anymesher.structural_pipeline import GeometryMutationPolicy, OverlapPolicy


GUIDE = Path(__file__).resolve().parents[1] / "docs" / "API.md"


def test_import_index_matches_public_namespace():
    index = GUIDE.read_text(encoding="utf-8").split("## Public import index", 1)[1]
    names = re.findall(r"`(\w+)`", "\n".join(
        row for row in index.splitlines() if row.startswith("|")
    ))
    assert Counter(names) == Counter(am.__all__)
    assert len(set(names)) == len(names)
    assert set(names) <= set(dir(am))
    assert all(hasattr(am, name) for name in names)
    with pytest.raises(AttributeError):
        getattr(am, "missing_public_symbol")


def test_discovery_does_not_import_regional_implementations():
    # Check a fresh package import regardless of prior test collection order.
    subprocess.run([sys.executable, "-B", "-c", """
import sys
import anymesher as am
assert 'remesh_region' in dir(am)
assert not any(name.startswith('anymesher.regional_') for name in sys.modules)
from anymesher import remesh_region
from anymesher.regional_patch import remesh_region as implementation
assert remesh_region is implementation
"""], check=True, timeout=30)


def test_policy_and_error_aliases_preserve_identity():
    assert am.GeometryMutationPolicy is GeometryMutationPolicy
    assert am.OverlapPolicy is OverlapPolicy
    assert am.QuadQualityRejected is QuadQualityRejected
    assert issubclass(am.QuadQualityRejected, am.MeshError)
    assert am.GeometryModel is ag.GeometryModel


def test_documented_surface_example():
    guide = GUIDE.read_text(encoding="utf-8")
    code, = re.findall(r"```python\n(.*?)\n```", guide, re.DOTALL)
    scope = {}
    exec(compile(code, str(GUIDE), "exec"), scope)
    result = scope["result"]
    assert isinstance(result, am.HybridMeshResult)
    assert result.certifiable and result.certification_mode is am.CertificationMode.STRICT
    assert result.mesh.quads and all(len(nodes) == 8 for nodes in result.mesh.quads.values())
    assert scope["face_report"]["requested"] == "quad-first"
    assert scope["quality"].ok
