"""Automatic approximation policy, separate from numerical geometry tolerances."""
from dataclasses import dataclass, field
from functools import wraps
from contextvars import ContextVar
_ACTIVE_LOCAL_FIELD = ContextVar("anymesher_local_field", default=None)
import math
from numbers import Real
from .errors import MeshError

def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise MeshError(f'{name} must be a finite positive real')
    try:
        value = float(value)
    except (ValueError, OverflowError):
        raise MeshError(f'{name} must be a finite positive real') from None
    if not math.isfinite(value) or value <= 0:
        raise MeshError(f'{name} must be a finite positive real')
    return value

@dataclass(frozen=True, slots=True)
class GeometryApproximationPolicy:
    """Relative to selected trim-loop enclosures, not curvature or clearance.

    The prospective default is 0.1 percent of the smallest loop enclosure span.
    A cap and the existing owner's numerical policy floor are absolute lengths.
    """
    relative_accuracy: float = 1e-3
    maximum_error: float | None = None
    adaptation: str = "local"

    def __post_init__(self):
        if self.adaptation not in ('local','scale'):
            raise MeshError('adaptation must be local or scale')
        object.__setattr__(self, 'relative_accuracy', _positive(self.relative_accuracy, 'relative_accuracy'))
        if self.maximum_error is not None:
            object.__setattr__(self, 'maximum_error', _positive(self.maximum_error, 'maximum_error'))

    def to_dict(self):
        return dict(relative_accuracy=self.relative_accuracy, maximum_error=self.maximum_error, adaptation=self.adaptation)

    @classmethod
    def from_dict(cls, value):
        if type(value) is not dict or set(value)-{'relative_accuracy', 'maximum_error', 'adaptation'}:
            raise MeshError('invalid automatic geometry approximation policy settings')
        return cls(**value)

@dataclass(frozen=True, slots=True)
class GeometryApproximationResolution:
    effective_error: float | None
    mode: str
    face_ids: tuple
    relative_accuracy: float | None
    reference_scale: float | None
    maximum_error: float | None
    policy_floor: float | None
    floor_limited: bool
    cap_limited: bool
    source: object
    _scale: object = field(repr=False, compare=False, default=None)
    adaptation: str = "scale"
    clearance_face_ids: tuple = ()
    connect_intent: bool = False
    _field: object = field(repr=False, compare=False, default=None)
    # Plate-to-shell section joints: the default policy then uses one common error, see _section_joints.
    section_joint_edges: tuple = ()

    def to_dict(self):
        from anygeometry.local_approximation_field import local_approximation_field_fingerprint
        local_identity=None if self._field is None else local_approximation_field_fingerprint(self._field)
        joints={} if not self.section_joint_edges else dict(section_joints=dict(method='common_error',
            edges=list(self.section_joint_edges)))
        return dict(**joints,local_field=local_identity,connect_intent=self.connect_intent,mode=self.mode, adaptation=self.adaptation, effective_error=self.effective_error,
            face_ids=list(self.face_ids), clearance_face_ids=list(self.clearance_face_ids), relative_accuracy=self.relative_accuracy,
            reference_scale=self.reference_scale, maximum_error=self.maximum_error,
            policy_floor=self.policy_floor, floor_limited=self.floor_limited,
            cap_limited=self.cap_limited,
            scale_definition=None if self._scale is None else self._scale.scale_definition,
            source=dict(model_id=str(self.source.model_id), revision=self.source.revision,
                        source_checksum=self.source.source_checksum))

def _automatic(policy, scale):
    relative = policy.relative_accuracy * scale.reference_scale
    if not math.isfinite(relative) or relative <= 0 or not math.isfinite(scale.policy_floor):
        raise MeshError('automatic approximation resolution is nonfinite or underflowed')
    if policy.maximum_error is not None and policy.maximum_error < scale.policy_floor:
        raise MeshError('automatic approximation maximum_error conflicts with owner policy floor')
    effective = max(relative, scale.policy_floor)
    capped = policy.maximum_error is not None and policy.maximum_error < effective
    if capped:
        effective = policy.maximum_error
    return GeometryApproximationResolution(effective, 'automatic', scale.face_ids,
        policy.relative_accuracy, scale.reference_scale, policy.maximum_error,
        scale.policy_floor, relative < scale.policy_floor, capped, scale.source, scale)

def resolve_geometry_approximation(geometry, faces=None, *, geometry_approximation_error=None,
                                   policy=None, cancellation_check=None, clearance_faces=None, connect_intent=False):
    """Resolve on original selected source faces before generation/qualification.

    Explicit scalar preserves legacy behavior; scalar plus policy is ambiguous.
    Automatic resolution only measures selected curvilinear faces. Uncurved-only
    requests have mode ``not_applicable`` and effective_error None.
    """
    if type(connect_intent) is not bool:raise MeshError('CONNECT intent must be an explicit boolean')
    import anygeometry as owner
    from ._material_region_binding import generation_curvilinear_faces, checked_geometry_approximation_error
    if geometry_approximation_error is not None and policy is not None:
        raise MeshError('geometry_approximation_error and automatic policy are mutually exclusive')
    scalar = checked_geometry_approximation_error(geometry_approximation_error)
    if type(policy) is dict:
        policy = GeometryApproximationPolicy.from_dict(policy)
    if policy is not None and type(policy) is not GeometryApproximationPolicy:
        raise MeshError('policy must be GeometryApproximationPolicy or its settings dictionary')
    from .hybrid import _face_ids
    selected = _face_ids(geometry, faces)
    clearance = selected if clearance_faces is None else _face_ids(geometry,clearance_faces)
    if not set(selected)<=set(clearance):raise MeshError("clearance context must contain generation faces")
    source = owner.query_approximation_source_binding(geometry, cancellation_check=cancellation_check)
    if scalar is not None:
        result = GeometryApproximationResolution(scalar, 'explicit', selected,
            None, None, None, None, False, False, source)
    else:
        from ._material_region_binding import straight_source_plane
        curved = tuple(face for face in generation_curvilinear_faces(geometry, selected)
                       if not straight_source_plane(geometry, face))
        if curved:
            scale = owner.query_trim_enclosure_scale(geometry, curved, cancellation_check=cancellation_check)
            if scale.source != source:
                raise MeshError('source changed during automatic approximation resolution')
            from dataclasses import replace
            chosen=policy or GeometryApproximationPolicy()
            from ._section_joints import require_unjoined_faces_apart, section_joint_edges
            joints=() if policy is not None else section_joint_edges(geometry,selected)
            if joints:
                # The local field has no proof for a plate that meets a shell along a section edge.
                chosen=replace(chosen,adaptation='scale')
            result = _automatic(chosen, scale)
            if joints:
                # a quick refusal; what is meshed is proved again (_resolve_public_approximation)
                require_unjoined_faces_apart(geometry,selected,result.effective_error,cancellation_check,around=clearance)
                result=replace(result,section_joint_edges=joints,clearance_face_ids=clearance)
            if chosen.adaptation=='local':
                from anygeometry.local_approximation_field import query_local_approximation_field
                local=query_local_approximation_field(geometry,clearance,relative_accuracy=chosen.relative_accuracy,
                    scale_error=result.effective_error,policy_floor=scale.policy_floor,cancellation_check=cancellation_check,
                    connect_intent=connect_intent)
                result=replace(result,adaptation='local',clearance_face_ids=clearance,connect_intent=connect_intent,_field=local)
        else:
            result = GeometryApproximationResolution(None, 'not_applicable', selected,
                None, None, None, None, False, False, source)
    owner.validate_approximation_source_binding(geometry, source, cancellation_check=cancellation_check)
    return result

def validate_geometry_approximation_binding(geometry, resolution, *, cancellation_check=None):
    import anygeometry as owner
    if type(resolution) is not GeometryApproximationResolution:
        raise MeshError('invalid geometry approximation resolution')
    owner.validate_approximation_source_binding(geometry, resolution.source,
                                              cancellation_check=cancellation_check)
    if resolution.mode == 'automatic':
        owner.validate_trim_enclosure_scale_binding(geometry, resolution._scale,
                                                   cancellation_check=cancellation_check)
        expected = _automatic(GeometryApproximationPolicy(resolution.relative_accuracy,
                              resolution.maximum_error), resolution._scale)
        from dataclasses import replace
        if resolution.adaptation=='local':
            from anygeometry.local_approximation_field import validate_local_approximation_field
            validate_local_approximation_field(geometry,resolution._field,cancellation_check=cancellation_check)
            from fractions import Fraction
            if (resolution._field.relative_accuracy!=Fraction(resolution.relative_accuracy)
                    or resolution._field.scale_error!=Fraction(resolution.effective_error)
                    or resolution._field.policy_floor!=Fraction(resolution.policy_floor)):
                raise MeshError('local field policy changed from resolution')
            if (not set(resolution.face_ids)<=set(resolution.clearance_face_ids)
                    or resolution.clearance_face_ids!=resolution._field.face_ids):
                raise MeshError('local clearance scope changed')
            if type(resolution.connect_intent) is not bool or resolution.connect_intent!=resolution._field.contact_intent:
                raise MeshError('local structural contact intent changed')
            expected=replace(expected,adaptation='local',clearance_face_ids=resolution.clearance_face_ids,
                connect_intent=resolution.connect_intent,_field=resolution._field)
        elif (resolution.adaptation!='scale' or resolution._field is not None or resolution.connect_intent
                or resolution.clearance_face_ids and not resolution.section_joint_edges):
            raise MeshError('invalid approximation adaptation context')
        if resolution.section_joint_edges:
            from ._section_joints import section_joint_edges
            if (resolution.adaptation!='scale' or not set(resolution.section_joint_edges)<=set(
                    section_joint_edges(geometry,tuple(sorted(geometry.faces))))
                    or not set(resolution.face_ids)<=set(resolution.clearance_face_ids)<=set(geometry.faces)):
                raise MeshError('plate-to-shell joints changed from resolution')
            expected=replace(expected,section_joint_edges=resolution.section_joint_edges,
                clearance_face_ids=resolution.clearance_face_ids)
        if expected != resolution:
            raise MeshError('geometry approximation resolution changed')
    elif resolution.mode == 'explicit':
        if resolution.connect_intent is not False:raise MeshError('fixed approximation has no conditional contact intent')
        _positive(resolution.effective_error, 'geometry_approximation_error')
    elif resolution.mode != 'not_applicable' or resolution.effective_error is not None or resolution.connect_intent is not False:
        raise MeshError('invalid geometry approximation resolution mode')

def _connected_native_extrusions(geometry, selected, options):
    """Distinguish interior cuts from disconnected polynomial tensor patches."""
    from anygeometry import CoonsSurface, ExtrudedSurface, plan_intersections
    from anygeometry.curves import Spline, Straight
    from ._material_region_binding import straight_source_plane
    from .preparation import StructuralPreparationOptions
    from ._stage_cancellation import check_stage

    controls = options.get("native_options")
    placement = (controls.get("point_placement") if isinstance(controls, dict)
                 else getattr(controls, "point_placement", None))
    if (len(selected) < 2 or options.get("order", "linear") != "linear"
            or options.get("strategy", "auto") not in ("auto", "native")
            or options.get("seeding") is not None or options.get("overrides")
            or placement != "frontal_delaunay" or options.get("quad_options") is not None
            or options.get("element_policy") is not None or options.get("face_element_policies")):
        return ()
    planes = {f for f in selected if straight_source_plane(geometry, f)}
    curves = set(selected) - planes
    if not planes or not curves:
        return ()
    for f in curves:
        face = geometry.faces[f]
        # Raw polynomial sweeps can carry a topology-backed Coons marker.
        # Only the later prepared extrusion binding can establish the support.
        if face.parameterization is not None or face.holes:
            return ()
        if type(face.surface) is ExtrudedSurface:
            continue
        if (type(face.surface) is not CoonsSurface or face.surface.has_boundaries
                or tuple(type(geometry.edges[u.edge].curve) for u in face.loop) not in (
                    (Spline, Straight, Spline, Straight), (Straight, Spline, Straight, Spline))):
            return ()
    prep = StructuralPreparationOptions.create(options.get("structural_preparation"))
    if not prep.automatic_face_connections or any(
            getattr(prep, key) is not None for key in prep.to_dict() if key.startswith("maximum_")):
        return ()
    check = options.get("cancellation_check")
    revision = geometry.revision
    check_stage(check, "native extrusion contact classification")
    if geometry.revision != revision:
        raise MeshError("source changed during native extrusion contact classification")
    plan = plan_intersections(geometry, selected, policy="connect")
    check_stage(check, "native extrusion contact classification complete")
    if geometry.revision != plan.revision or geometry.model_id != plan.model_id:
        raise MeshError("source changed during native extrusion contact classification")
    connected = {owner for arrangement in plan.arrangements for path in arrangement.paths
                 if planes.intersection(path.owners) for owner in path.owners}
    return tuple(sorted(curves)) if curves <= connected else ()


def _unjoined_faces_apart(geometry, faces, resolution, cancellation_check):
    """Beside plate-to-shell joints: the proof for the very faces that are meshed, whatever model the resolution is for."""
    if not resolution.section_joint_edges:
        return None
    from .hybrid import _face_ids
    from ._section_joints import require_unjoined_faces_apart
    if not set(resolution.clearance_face_ids)<=set(geometry.faces):
        raise MeshError('faces that a plate-to-shell joint must keep clear of are missing from the meshed model')
    return require_unjoined_faces_apart(geometry, _face_ids(geometry, faces), resolution.effective_error,
        cancellation_check, around=resolution.clearance_face_ids)


def _record_approximation(result, resolution, unjoined, cancellation_check):
    """The resolution in the diagnostics of a finished mesh; one with plate-to-shell joints is checked first."""
    report = resolution.to_dict()
    if resolution.section_joint_edges:
        from ._section_joints import require_elements_apart
        report['section_joints'].update(unjoined_face_pairs=unjoined,
            element_pairs=require_elements_apart(result.mesh, cancellation_check))
    if hasattr(result, 'extra_diagnostics'):
        result.extra_diagnostics['geometry_approximation'] = report
    else:
        result.mesh.hybrid_diagnostics['geometry_approximation'] = report


def _resolve_public_approximation(function):
    """Bind automatic resolution across every return and user callback."""
    @wraps(function)
    def wrapped(geometry, **options):
        if "_connected_extrusions" in options:
            raise MeshError("connected extrusion selection requires an owner intersection plan")
        import anygeometry as owner
        policy = options.pop('geometry_approximation_policy', None)
        supplied=options.pop('geometry_approximation_resolution',None)
        original=options.pop('geometry_approximation_source',None)
        if supplied is not None:
            if original is None or policy is not None:
                raise MeshError('live approximation resolution requires original source and no new policy')
            validate_geometry_approximation_binding(original,supplied,cancellation_check=options.get('cancellation_check'))
            if options.get('geometry_approximation_error') != supplied.effective_error:
                raise MeshError('resolved approximation scalar does not match live resolution')
            if options.get('face_ids') is not None:
                options['face_ids']=tuple(options['face_ids'])
            # the proof beside plate-to-shell joints is for the model that is meshed, which may be a copy of the source
            meshed=(owner.query_approximation_source_binding(geometry) if supplied.section_joint_edges else None)
            unjoined=_unjoined_faces_apart(geometry,options.get('face_ids'),supplied,options.get('cancellation_check'))
            token=_ACTIVE_LOCAL_FIELD.set((original,supplied._field) if supplied._field is not None else None)
            try: result=function(geometry,**options)
            finally: _ACTIVE_LOCAL_FIELD.reset(token)
            _record_approximation(result,supplied,unjoined,options.get('cancellation_check'))
            validate_geometry_approximation_binding(original,supplied,cancellation_check=options.get('cancellation_check'))
            if meshed is not None: owner.validate_approximation_source_binding(geometry,meshed)
            return result
        if original is not None:raise MeshError('approximation source requires live resolution')
        scalar = options.get('geometry_approximation_error')
        if scalar is not None and policy is not None:
            raise MeshError('geometry_approximation_error and automatic policy are mutually exclusive')
        if scalar is not None:
            return function(geometry, **options)
        # Materialize once so generators select the same faces in both layers.
        faces = options.get('face_ids')
        if faces is not None:
            faces = tuple(faces)
            options['face_ids'] = faces
        from .hybrid import _face_ids
        from ._material_region_binding import generation_curvilinear_faces
        selected = _face_ids(geometry, faces)
        from ._material_region_binding import direct_quad_chart
        if (policy is None and options.get("quad_options") is not None
                and direct_quad_chart(geometry, selected)):
            return function(geometry, **options)
        if not generation_curvilinear_faces(geometry, selected):
            if policy is not None:
                if type(policy) is dict:
                    GeometryApproximationPolicy.from_dict(policy)
                elif type(policy) is not GeometryApproximationPolicy:
                    raise MeshError('policy must be GeometryApproximationPolicy or its settings dictionary')
            return function(geometry, **options)
        if policy is None:
            connected = _connected_native_extrusions(geometry, selected, options)
            if connected:
                return function(geometry, _connected_extrusions=connected, **options)
        callback = options.get('cancellation_check')
        resolution = resolve_geometry_approximation(geometry, faces, policy=policy,
                                                    cancellation_check=callback)
        options['geometry_approximation_error'] = resolution.effective_error
        unjoined = _unjoined_faces_apart(geometry, faces, resolution, callback)
        token=_ACTIVE_LOCAL_FIELD.set((geometry,resolution._field) if resolution._field is not None else None)
        try: result = function(geometry, **options)
        finally: _ACTIVE_LOCAL_FIELD.reset(token)
        if resolution.mode == 'automatic':
            _record_approximation(result, resolution, unjoined, callback)
        validate_geometry_approximation_binding(geometry, resolution, cancellation_check=callback)
        return result
    return wrapped
