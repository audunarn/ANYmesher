"""Transfer geometry-owned interior edge seeds into the native face triangulation."""
import numpy as np

from .errors import MeshError


def face_interior_edges(geometry, face_id):
    query = getattr(geometry, "interior_edges_for_face", None)
    return () if query is None else query(face_id)


def interior_joint_inputs(geometry, mesh, face_id, edge_ids, loops, project):
    boundary = {int(node): row for loop in loops for node, row in zip(loop.node_ids, loop.uv, strict=True)}
    pins = {}
    owners = {}
    segments = []
    segment_nodes = []

    def register(node):
        point = tuple(mesh.nodes[node])
        previous = owners.setdefault(point, node)
        if previous != node:
            raise MeshError(f"face {face_id} cannot embed distinct joint/boundary nodes "
                            f"{previous} and {node} at the same stored XYZ {point}")

    for node in boundary:
        register(node)
    for edge in edge_ids:
        # The PSLG owns corners. Promotion binds the intervening station
        # IDs to the corresponding core sides on every incident face.
        nodes = mesh.nodes_of_edge[edge][::2 if mesh.is_quadratic else 1]
        rows = []
        for node in nodes:
            register(node)
            if node in boundary:
                row = boundary[node]
            else:
                if node not in pins:
                    pins[node] = project(geometry, geometry.faces[face_id], face_id, mesh.nodes[node])
                row = pins[node]
            rows.append(row)
        for i in range(len(nodes) - 1):
            segments.append(np.asarray(rows[i:i + 2], dtype=float))
            segment_nodes.extend(nodes[i:i + 2])

    # PSLG input order is loops, explicit pins, then each constraint endpoint.
    # Bind repeated occurrences by the global edge registry's node identity.
    source_nodes = [node for loop in loops for node in loop.node_ids]
    source_nodes.extend(pins)
    source_nodes.extend(segment_nodes)
    return tuple(segments), np.asarray(list(pins.values()), dtype=float).reshape(-1, 2), dict(enumerate(source_nodes))
