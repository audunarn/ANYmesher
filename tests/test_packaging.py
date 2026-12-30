"""Packaging metadata has to agree with the code it describes.

A version that drifts from pyproject.toml is invisible until a release is cut
with the wrong number on it, and an allowlist that drifts from the declared
dependencies turns the layering check into decoration.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tarfile
import tomllib
from pathlib import Path

import numpy as np
import pytest

import anymesher
from anymesher.errors import MeshError
from anymesher.native_cpp import COMPILED_TRIANGULATION_AVAILABLE
from anymesher.triangulation import constrained_planar_triangulation
from test_layering import ALLOWED_THIRD_PARTY, OPTIONAL_IMPORT_EXCEPTIONS

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]

_REQUIREMENT_NAME = re.compile(r"^[A-Za-z0-9._-]+")


def _pyproject() -> dict:
    return tomllib.loads((REPOSITORY_ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _declared_dependencies() -> set[str]:
    project = _pyproject()["project"]
    requirements = list(project.get("dependencies", ()))
    for extra in project.get("optional-dependencies", {}).values():
        requirements.extend(extra)
    names = set()
    for requirement in requirements:
        match = _REQUIREMENT_NAME.match(requirement.strip())
        if match:
            names.add(match.group(0).lower().replace("_", "-"))
    return names


def test_version_matches_pyproject() -> None:
    assert anymesher.__version__ == _pyproject()["project"]["version"]


def test_optional_solid_provider_is_explicit_and_outside_base_requirements() -> None:
    project = _pyproject()['project']
    assert project['optional-dependencies']['solids-pytetwild'] == ['pytetwild==0.4.2']
    assert not any('pytetwild' in requirement.lower() for requirement in project['dependencies'])


def test_release_metadata_is_0_5_0_alpha_and_mpl_2_0() -> None:
    project = _pyproject()["project"]
    assert project["version"] == "0.5.1"
    assert project["requires-python"] == ">=3.14"
    assert project["license"] == "MPL-2.0"
    assert "Development Status :: 3 - Alpha" in project["classifiers"]


def test_release_license_bundle_is_complete_and_consistent() -> None:
    project = _pyproject()
    assert project["tool"]["setuptools"]["license-files"] == [
        "LICENSE",
        "NOTICE",
        "THIRD_PARTY_NOTICES.md",
        "docs/LICENSE.md",
    ]
    license_text = (REPOSITORY_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert license_text.startswith("Mozilla Public License Version 2.0\n")
    notice = (REPOSITORY_ROOT / "NOTICE").read_text(encoding="utf-8")
    assert "Copyright (c) Audun Nyhus" in notice
    assert "Starting with version 0.4.0" in notice
    third_party = (REPOSITORY_ROOT / "THIRD_PARTY_NOTICES.md").read_text(
        encoding="utf-8"
    )
    assert "NumPy" in third_party
    assert "ANYgeometry" in third_party
    assert "Gmsh" in third_party
    docs_license = (REPOSITORY_ROOT / "docs/LICENSE.md").read_text(
        encoding="utf-8"
    )
    assert "CC BY 4.0" in docs_license
    assert "MPL-2.0" in docs_license


def test_distribution_and_repository_names_match() -> None:
    project = _pyproject()["project"]
    assert project["name"] == "ANYmesher"
    repository = "https://github.com/audunarn/ANYmesher"
    assert project["urls"]["Repository"] == project["urls"]["Homepage"] == repository
    assert project["urls"]["Issues"] == repository + "/issues"


def test_allowed_third_party_imports_are_declared_dependencies() -> None:
    declared = _declared_dependencies()
    permitted = set(ALLOWED_THIRD_PARTY)
    for extra in OPTIONAL_IMPORT_EXCEPTIONS.values():
        permitted |= set(extra)
    undeclared = sorted(
        name for name in permitted if name.lower().replace("_", "-") not in declared
    )
    assert not undeclared, (
        "the layering allowlist permits imports that pyproject.toml does not "
        f"install in any extra: {undeclared}"
    )


def test_run_gui_bootstraps_without_an_install() -> None:
    """The IDE Run-button entry point must work in a bare checkout.

    Executed with a run_name other than ``__main__`` so the path bootstrap and
    the import run but the window does not open.
    """

    import runpy

    script = REPOSITORY_ROOT / "run_gui.py"
    assert script.is_file()

    namespace = runpy.run_path(str(script), run_name="not_main")
    assert callable(namespace["main"])
    assert namespace["main"].__module__ == "anymesher.gui"
    assert 'if __name__ == "__main__":\n    raise SystemExit(main())' in script.read_text(
        encoding="utf-8"
    )


def test_anygeometry_release_dependency_floor_is_exact() -> None:
    project = _pyproject()["project"]
    geometry_requirements = [
        requirement
        for requirement in project["dependencies"]
        if requirement.lower().startswith("anygeometry")
    ]
    assert geometry_requirements == ["ANYgeometry[planar]>=0.4.7,<0.5"]
    assert project["optional-dependencies"]["planar"] == []


def test_release_workflows_pin_geometry_and_disabled_native_cell() -> None:
    from collections import Counter
    from test_mesh_caller_ci_contract import (CURRENT_GEOMETRY_REF,OLD_GEOMETRY_REF,
        OLD_MESHER_REF,owner_checkout_pins,ORDINARY,FULL,condition)
    geometry_ref = CURRENT_GEOMETRY_REF
    ci = (REPOSITORY_ROOT / ".github/workflows/ci.yml").read_text(
        encoding="utf-8"
    )
    publish = (REPOSITORY_ROOT / ".github/workflows/publish.yml").read_text(
        encoding="utf-8"
    )

    assert Counter(owner_checkout_pins(ci)) == Counter({
        ('ANYgeometry',geometry_ref,'.ecosystem/ANYgeometry'):8,
        ('ANYgeometry',OLD_GEOMETRY_REF,'.s0-old-geometry'):2,
        ('ANYmesher',OLD_MESHER_REF,'.s0-old-mesher'):2})
    assert publish.count("repository: audunarn/ANYgeometry") == 1
    assert publish.count(f"ref: {geometry_ref}") == 1
    assert owner_checkout_pins(publish) == [('ANYgeometry',geometry_ref,'.ecosystem/ANYgeometry')]
    assert 'ANYMESHER_DISABLE_NATIVE: "1"' in ci
    assert (
        "tests/test_packaging.py::test_disabled_native_build_is_absence_only"
        in ci
    )

    assert ci.count(
        'python -m pip install -e ".[dev,planar]"'
    ) == 5  # Four existing jobs plus the required immutable caller profile.
    assert ci.count('python -m pip install -e ".[dev,planar]" \'numpy==2.4.6\' \'scipy==1.17.1\'') == 1
    assert ci.count(
        'python -m pip install -e ".[dev,gmsh,planar]"'
    ) == 1
    assert ci.count(
        'python -m pip install -e ".[dev]"'
    ) == 1
    assert 'python -m pip install -e ".[dev,gmsh]"' not in ci
    assert ci.count("tools/release_wheel_smoke.py") == 1
    assert ci.count("--expect-version 0.5.1 --require-native") == 1
    assert ci.count("name: Install Ubuntu Gmsh runtime") == 1
    assert ci.count("if: runner.os == 'Linux'") == 1
    assert ci.count("sudo apt-get update") == 1
    assert ci.count(
        "sudo apt-get install --yes --no-install-recommends libglu1-mesa"
    ) == 1
    gmsh_job = ci.split("\n  gmsh:\n", 1)[1].split("\n  wheel:\n", 1)[0]
    assert "- run: python -m pytest\n" not in gmsh_job
    assert "name: Qualify the optional Gmsh backend contracts" in gmsh_job
    assert "tests/test_backends.py" in gmsh_job
    assert "tests/test_geometry_owner_integration.py" in gmsh_job
    assert (
        "tests/test_release_correctness_guards.py::"
        "test_gmsh_session_restores_callers_sigint"
    ) in gmsh_job
    assert ci.startswith("name: Tests\nrun-name: ${{ inputs.s0_diagnostic_only == true && 'DIAGNOSTIC ONLY - six S0 Mac faces' || 'Tests' }}\n\non:\n  push:\n")
    assert "\n  pull_request:\n" in ci
    assert "\n  workflow_dispatch:\n" in ci
    assert "\n  schedule:\n" in ci
    job_starts = list(re.finditer(r"(?m)^  ([a-z][a-z0-9-]+):\n", ci.split("\njobs:\n", 1)[1]))
    job_section = ci.split("\njobs:\n", 1)[1]
    job_blocks = {
        match.group(1): job_section[match.end():
                                    job_starts[index + 1].start()
                                    if index + 1 < len(job_starts)
                                    else len(job_section)]
        for index, match in enumerate(job_starts)
    }
    assert "python tools/run_dev_smoke.py" in job_blocks["smoke"]
    assert set(job_blocks) == set(ORDINARY) | {'s0-diagnostic'}
    assert condition(job_blocks['smoke']) == 'inputs.s0_diagnostic_only != true'
    assert condition(job_blocks['s0-diagnostic']) == 'inputs.s0_diagnostic_only == true'
    assert all(condition(job_blocks[name]) == 'inputs.s0_diagnostic_only != true && ('+FULL+')'
               for name in ORDINARY[1:])

    assert publish.startswith(
        "name: Build release artifacts\n\non:\n  workflow_dispatch:\n"
    )
    assert "description: Publish the validated bundle to production PyPI" in publish
    assert "required: true\n        type: boolean\n        default: false" in publish
    assert "publish:\n    if: ${{ inputs.publish }}\n    needs: bundle" in publish
    assert "release:" not in publish
    assert "repository-url:" not in publish
    assert publish.count("id-token: write") == 1
    assert publish.count("pypa/gh-action-pypi-publish@release/v1") == 1
    assert "password:" not in publish
    assert "username:" not in publish
    assert "skip-existing:" not in publish
    assert "name: pypi" in publish
    assert "url: https://pypi.org/p/ANYmesher" in publish
    assert "name: ANYmesher-0.5.1-pypi-distributions" in publish
    assert "dist/*.whl" in publish
    assert "dist/*.tar.gz" in publish
    assert "permissions:\n  contents: read" in publish
    assert publish.count(
        'os: [windows-latest, ubuntu-latest, macos-latest]'
    ) == 1
    assert publish.count(
        'CIBW_BUILD: "cp314-*"'
    ) == 1
    assert publish.count('CIBW_ENVIRONMENT: "ANYMESHER_REQUIRE_NATIVE=1"') == 1
    assert "expected 3 wheels" in publish
    # The bundle validator must expect the geometry floor that the wheels declare.
    assert '("anygeometry", "<0.5,>=0.4.7", ("planar",))' in publish
    assert "ANYgeometry[planar]>=0.4.7,<0.5" in (REPOSITORY_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'expected_pythons = {"cp314"}' in publish
    assert 'name: ANYmesher-0.5.1-release-bundle' in publish
    assert 'sdist = root / "anymesher-0.5.1.tar.gz"' in publish
    assert 'root.glob("anymesher-0.5.1-*.whl")' in publish
    assert '"version": "0.5.1"' in publish
    assert "ANYmesher-0.5.1-SHA256SUMS.txt" in publish
    assert "ANYmesher-0.5.1-release-manifest.json" in publish
    assert 'metadata["License-Expression"] != "MPL-2.0"' in publish
    assert "sdist missing license files" in publish
    assert "license file set mismatch" in publish
    assert "python -m twine check --strict dist/*.whl dist/*.tar.gz" in publish
    assert "expected_base_requirements" in publish
    assert "RECORD self-row must be blank" in publish
    assert "RECORD integrity mismatch" in publish
    assert publish.count("tools/release_wheel_smoke.py") == 1
    assert publish.count("--expect-version 0.5.1 --require-native") == 1


def test_sdist_contains_the_installed_wheel_smoke_and_cylinder_fixture(
    tmp_path: Path,
) -> None:
    output = tmp_path / "dist"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "build",
            "--no-isolation",
            "--sdist",
            "--outdir",
            str(output),
            str(REPOSITORY_ROOT),
        ],
        check=True,
        cwd=REPOSITORY_ROOT,
    )
    archives = list(output.glob("anymesher-0.5.1.tar.gz"))
    assert len(archives) == 1
    with tarfile.open(archives[0], mode="r:gz") as archive:
        members = set(archive.getnames())
    root = "anymesher-0.5.1"
    assert f"{root}/tools/release_wheel_smoke.py" in members
    assert f"{root}/tools/run_dev_smoke.py" in members
    assert f"{root}/benchmarks/native_v2_cylinder_cases.py" in members
    assert f"{root}/src/anymesher/_exact_probe_native.hpp" in members
    for pattern in ("src/anymesher/*.hpp", "src/cpp/include/anymesher/*.hpp", "src/cpp/tests/*.cpp"):
        for path in REPOSITORY_ROOT.glob(pattern):
            assert f"{root}/{path.relative_to(REPOSITORY_ROOT).as_posix()}" in members
    assert f"{root}/src/cpp/CMakeLists.txt" in members
    assert f"{root}/src/anymesher/_exact_arithmetic_check.py" in members
    assert f"{root}/tests/test_exact_arithmetic_contraction.py" in members


@pytest.mark.skipif(
    os.environ.get("ANYMESHER_DISABLE_NATIVE") != "1",
    reason="requires the fresh disabled-native build cell",
)
def test_disabled_native_build_is_absence_only() -> None:
    assert COMPILED_TRIANGULATION_AVAILABLE is False

    points = np.asarray(
        ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
        dtype=np.float64,
    )
    result = constrained_planar_triangulation(points, (0, 1, 2, 3))

    assert result.requested_backend == "auto"
    assert result.selected_backend == "python"
    assert result.actual_backend == "python"
    assert result.fallback_reason == "native_capability_absent"
    with pytest.raises(MeshError, match="no native triangulation boundary"):
        constrained_planar_triangulation(
            points,
            (0, 1, 2, 3),
            backend="native",
        )
