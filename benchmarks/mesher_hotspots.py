"""Small, single-process performance probes for mesh construction and validation.

Run this same script twice with PYTHONPATH pointing to each checkout's src and
the same ANYgeometry provider. Keep setup, validation and hashing outside the
timed region. With --reference, each warmup must reproduce its baseline before
timed repeats. Each repeat must reproduce the warmup's output. These probes
complement the application jobs and native-v2 development harness.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import statistics
from time import perf_counter

import numpy as np

import anymesher
from anymesher import Mesh, verify_mesh_quality


def _grid(n):
    points = np.array([(x, y) for y in range(n+1) for x in range(n+1)], dtype=float)
    cells = np.array([(k, k+1, k+n+2, k+n+1)
                      for k in range(n*(n+1)) if k % (n+1) < n], dtype=np.int64)
    return points, cells


def _shells(n):
    points, cells = _grid(n)
    x, y = points.T
    xyz = np.column_stack((x+.125*y, y, .05*np.sin(x)*np.cos(y)))
    return Mesh(nodes=dict(enumerate(xyz, 1)),
                quads={i: tuple(map(int, row+1)) for i, row in enumerate(cells, 1)})


def _mapped(order):
    from anygeometry import GeometryModel
    from anymesher.mapped import generate_mesh

    geometry = GeometryModel()
    points = geometry.add_points([(0., 0., 0.), (1., 0., 0.), (1., 1., 0.), (0., 1., 0.)])
    face = geometry.add_plate(points)
    geometry.add_sheet((face,))

    def check(mesh):
        grid = mesh.grid_of_face[face]
        if len(mesh.quads) != 6400 or mesh.order != order:
            raise ValueError("unexpected mapped grid")
        return {"nodes": _array_digest(list(mesh.nodes.values())),
                "node_ids": _array_digest(list(mesh.nodes)),
                "grid": _array_digest(grid), "element_ids": _array_digest(list(mesh.quads)),
                "connectivity": _array_digest(list(mesh.quads.values()))}

    return lambda: generate_mesh(geometry, target_size=1./80, order=order), check


def _connectivity():
    from anymesher.mesh_bvh import MeshElementBVH

    mesh = _shells(100)

    def check(index):
        if index._records is not None or len(index.active_elements) != 10000:
            raise ValueError("connectivity snapshot unexpectedly built or lost shells")
        return {"ids": _array_digest(index.element_ids),
                "coordinates": _array_digest(list(index._shell_coordinates.values())),
                "nodes": _array_digest([row for kind, row in index._shells.values()])}

    return lambda: MeshElementBVH._connectivity_only(mesh), check


def _quality():
    mesh = _shells(64)
    return lambda: verify_mesh_quality(mesh), lambda value: value.as_dict()


def _s3():
    from anymesher.s3_repair import repair_s3_admission

    mesh = _shells(32)
    # Boundary triangles clear the floor but miss the preferred angle. Each
    # geometry-bound edge must be refused without changing its neighbor.
    for i in range(24):
        a = len(mesh.nodes)+1
        x = 40.+2*i
        mesh.nodes[a] = np.array((x, 0., 0.))
        mesh.nodes[a+1] = np.array((x+1., 0., 0.))
        mesh.nodes[a+2] = np.array((x+1., math.tan(math.radians(20.)), 0.))
        mesh.tris[2000+i] = (a, a+1, a+2)
        for j, edge in enumerate(((a, a+1), (a+1, a+2), (a+2, a))):
            mesh.nodes_of_edge[3*i+j+1] = list(edge)
    owners = dict.fromkeys(mesh.tris, (0., 0., 1.))

    def check(result):
        if (not result.admission.admitted or not result.refinement_attempts
                or result.refinement_splits or result.mesh.tris != mesh.tris):
            raise ValueError("S3 benchmark did not preserve bound triangles")
        return {"attempts": [asdict(a) for a in result.attempts],
                "refinement_attempts": result.refinement_attempts,
                "admission": asdict(result.admission)}

    return lambda: repair_s3_admission(mesh, element_owner_normals=owners), check


def _mixed():
    from anymesher._physical_mixed_repair import repair_mixed_core_coordinates
    from anymesher.core import MeshCore
    from anymesher.quality_v2 import evaluate_quality
    from anymesher.surface_mesh import (
        SurfaceMeshOptions, _published_growth, _quality_threshold_report,
    )

    fixture = Path(__file__).resolve().parents[1] / "tests/data/deep_planar_growth.npz"
    with np.load(fixture, allow_pickle=False) as data:
        uv, fixed = data["uv"], data["fixed"].tolist()
        core = MeshCore(data["xyz"], data["tri"], data["quad"],
                        triangle_active=data["ta"], quad_active=data["qa"])
    before = uv.tobytes()
    options = SurfaceMeshOptions(target_size=.32)

    def physical(rows):
        return np.column_stack((rows, np.zeros(len(rows))))

    def jacobians(rows):
        return np.repeat(np.eye(3, 2)[None], len(rows), axis=0)

    def check(result):
        made, used, truncated = result
        final = MeshCore(physical(made), core.triangle_connectivity, core.quad_connectivity,
                         triangle_active=core.triangle_active, quad_active=core.quad_active)
        growth, poor = _published_growth(final, 1.5)
        if (not 0 < used <= 512 or truncated or poor or growth > 1.5
                or uv.tobytes() != before or made[fixed].tobytes() != uv[fixed].tobytes()
                or not _quality_threshold_report(evaluate_quality(final), options)["accepted"]):
            raise ValueError("mixed growth repair drift")
        return {"uv": _array_digest(made), "trials": used, "growth": growth}

    return lambda: repair_mixed_core_coordinates(
        uv, core.triangle_connectivity, core, options, physical, fixed,
        evaluate_jacobians=jacobians), check


def _smart():
    from anymesher._smart_mapped_prototype import build_smart_mapped

    outer = ((0., 0.), (8., 0.), (8., 4.), (8., 6.), (0., 6.), (0., 1.))
    constraint = (((0., 1.), (8., 4.)),)

    def check(result):
        return {"points": _array_digest(result.points), "quads": _array_digest(result.quads),
                "triangles": _array_digest(result.triangles),
                "constraints": _array_digest(result.constraints),
                "geometric_work": result.diagnostics["geometric_work"]}

    return lambda: build_smart_mapped(outer, constraints=constraint, target_size=.5), check


def _triangles(n):
    points, cells = _grid(n)
    tris = np.ascontiguousarray(np.vstack((cells[:, [0, 1, 2]], cells[:, [0, 2, 3]])))
    return points, tris, (0, n, len(points)-1, len(points)-n-1)


def _lattice():
    from anymesher.surface_mesh import _target_points

    outer = np.array([(0., 0.), (120., 0.), (120., 85.), (71., 85.),
                      (62., 60.), (50., 85.), (0., 85.)])
    hole = np.array([(20., 30.), (30., 50.), (40., 30.)])

    def generate():
        stats = {}
        points = _target_points(outer, (hole,), (), 1., statistics=stats)
        return points, stats

    def check(result):
        points, stats = result
        if len(points) != stats["accepted_points"] or not stats["distance_checks"]:
            raise ValueError("unexpected lattice coverage")
        return {"points": _array_digest(points), "work": stats}

    return generate, check


def _validate():
    from anymesher.triangulation import _prepare_pslg, _strict_native_triangles

    points, cells, corners = _triangles(24)
    plan = _prepare_pslg(points, corners, (), (), None)
    return (lambda: _strict_native_triangles(points, cells, plan),
            lambda made: {"triangles": _array_digest(made), "count": len(made)})


def _polish():
    from anymesher.surface_mesh import (
        SurfaceMeshOptions, _make_candidate, _polish_quality_candidate,
    )

    points, cells, corners = _triangles(64)
    points[len(points)//2] += (.62, -.27)
    protected = np.array(list(zip(corners, corners[1:]+corners[:1])), dtype=np.int64)
    options = SurfaceMeshOptions(recombine=False)
    candidate = _make_candidate(points, cells, settings=options)
    if not candidate.report["poor_element_ids"]:
        raise ValueError("missing polish work")

    def check(result):
        if not result.moved_nodes:
            raise ValueError("polish did not move a node")
        return {"points": _array_digest(result.points), "cells": _array_digest(result.triangles),
                "moved": result.moved_nodes, "report": result.report}

    return lambda: _polish_quality_candidate(
        candidate, protected, np.empty((0, 2)), options, {}), check


def _array_digest(value):
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256(repr((array.shape, array.dtype.str)).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


CASES = {"connectivity": _connectivity, "quality": _quality, "s3": _s3, "mixed": _mixed, "smart": _smart,
         "validation": _validate, "polish": _polish, "lattice": _lattice,
         "mapped_q4": lambda: _mapped("linear"), "mapped_q8": lambda: _mapped("quadratic")}


def _result_digest(result):
    encoded = json.dumps(result, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _reference(path, cases):
    """Validate the control before starting any setup or measurements."""
    expected = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            name = row["case"]
            if name in expected or row["digest"] != _result_digest(row["result"]):
                raise ValueError(f"duplicate or inconsistent reference for {name}")
            expected[name] = row["digest"]
    for name in cases:
        if name not in expected:
            raise ValueError(f"reference missing {name}")
    return expected


def measure(name, repeats, reference=None):
    operation, check = CASES[name]()
    expected = check(operation())
    digest = _result_digest(expected)
    if reference is not None and digest != reference:
        raise ValueError(f"{name} differs from reference at warmup ({digest} != {reference})")
    samples = []
    for _ in range(repeats):
        before = perf_counter()
        result = operation()
        samples.append(perf_counter()-before)
        if check(result) != expected:
            raise ValueError(f"{name} changed between repetitions")
        del result
    return {"case": name, "source": str(anymesher.__file__), "seconds": samples,
            "median_s": statistics.median(samples), "digest": digest,
            "result": expected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--repeats", type=int, choices=(1, 7), default=7)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="baseline JSONL for warmup checks")
    args = parser.parse_args()
    if len(args.cases) != len(set(args.cases)):
        parser.error("choose each case only once")
    controls = _reference(args.reference, args.cases) if args.reference else {}
    from anymesher import native_cpp
    import anygeometry

    print("source", anymesher.__file__, anygeometry.__file__)
    print("compiled quality", native_cpp.COMPILED_QUALITY_PIPELINE_AVAILABLE)
    with args.output.open("x", encoding="utf-8") as stream:
        for name in args.cases:
            row = measure(name, args.repeats, controls.get(name))
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            print(name, row["median_s"], row["digest"], flush=True)


if __name__ == "__main__":
    main()
