# Solid mesh for joints of flat plates

`mesh_plate_joint(body)` makes a tetrahedral mesh of the body that `anygeometry.joined_plates.join_plates` gives for flat plates in a box.
The same body always gives the same mesh: nothing is random, nothing is iterated, and no outside mesher is used.
It needs an ANYgeometry with `anygeometry.joined_plates`; an older one is refused (`GEOMETRY_TOO_OLD`).

```python
from anygeometry.joined_plates import JoinBox, ThickPlate, join_plates
from anymesher import mesh_plate_joint

body = join_plates([ThickPlate("flange", "f", flange_corners, 0.010), ThickPlate("web", "w", web_corners, 0.008)],
                   JoinBox((0, 0, 0), (0.1, 0.1, 0.1)))
mesh = mesh_plate_joint(body, stations=(0.0, 0.03))      # metres, as global coordinates along the weld
```

**Covered now:** plates at right angles to one another and along the box, such as a square T. Other joints are refused by name.

## How it works

1. The direction `d` of the joint is the box axis that every plate contains or stands square to.
2. The section across `d` is divided into rectangles that follow every line of the body, smallest at the weld toe, and each rectangle into two triangles.
3. Layers along `d` follow every level where a plate starts or ends. A layer is placed round each station.
4. Each triangle in a layer where the body has material is a prism, and each prism three tetrahedra. The columns of the picture have a fixed
   order, and the diagonal on a side goes from the lower node of the earlier column to the upper node of the later one, so neighbours agree.

The mesh is made in the joint's own axes, so moving the joint, or turning it in quarter turns, gives the same elements.
If the joint with its stations is symmetric (a T with one station in the middle), its mesh is not, and a turn can give the mesh that is the same after
that symmetry. Station places are rounded to 1e-9 m: a station on such a limit can move layers by 1e-9 m when the joint is moved.

## Choices

| Argument | Meaning |
|---|---|
| `toe_divisions` | elements through the plate at the toe, an odd number; 3 if not given. The reading points at 0.5 and 1.5 thicknesses then lie in the middle of a row |
| `stations` | where along the weld stress will be read |
| `largest_size` | limit (m) for elements far from the toe; the angles limit them too |
| `max_unknowns` | at most 120 000 displacement unknowns, 3 x (corners + edges); a mesh above it is refused, never made coarser |

Limits that hold always: at least 15 degrees between two faces of an element, and no reading point nearer to a border between elements than a
tenth of the element size at the toe. `mesh.provenance["reading_points"]` lists the points with their distance; a station on or beyond an end of the joint
is listed as `inside=False`.

## Result

A `VolumeMesh`, as from the other volume meshers. Cell groups: `plate:<name>`. Boundary groups: `plate:<name>`, `top:<name>`, `bottom:<name>`,
`edge:<name>`, and `cut:<name>:<side>` with the box side `xm`, `xp`, `ym`, `yp`, `zm` or `zp`. A joined body is not stored in a model, so `face_owners` holds
`JointSurface` records (signature of the body, number of the surface, plate, kind, box side) in place of face handles. `validate_volume_mesh` refuses such a mesh.

Before the mesh is given out it is checked that all volumes are positive, that no two elements overlap, that the outer triangles cover every surface of the
body exactly once, and that the volume is the one of the body. `validate_plate_joint_mesh(mesh, body)` repeats the check against a body, with names and fingerprints.
`provenance["fingerprints"]` has two SHA-256 values: one of the elements with all names, one of the coordinates. On one computer both are the same in every run.

## Refused by name (`PlateJointRefused.code`)

| Code | When |
|---|---|
| `NO_COMMON_DIRECTION` | no direction exists that every plate contains or stands square to |
| `BOX_NOT_ALIGNED` | the box is not along the plates |
| `UNSUPPORTED_JOINT_ANGLE` | plates at another angle than 90 degrees |
| `SECTION_NOT_CONSTANT` | the section changes along the joint, as with a narrowing plate |
| `THIN_GAP` | two lines, levels or stations are too close for elements with good angles; both are named. For many stations close together the search can miss layers that only just fit |
| `QUALITY_NOT_REACHED` | an angle or the distance of a reading point misses its limit, or `largest_size` is below the size at the toe |
| `TOO_MANY_ELEMENTS` | more unknowns than allowed |
| `NOT_ONE_BODY` | the plates do not form one body |
| `GEOMETRY_TOO_OLD` | ANYgeometry has no `joined_plates` |

Curved plates, holes and plates that are not flat are refused by `join_plates`.

## Measured

Square T, flange 10 mm, web 8 mm, 200 mm across, pulled with 100 MPa at the top of the web, plane strain, ANYsolid
with quadratic displacement. The reference is an independent two-dimensional calculation (`tools/plate_joint_reference.py`, own error below 0.05 %).
The table gives the larger error of the two sides of the web.

| Elements through the plate | Flange held at its sides: flange at 0.5 t (989.1 MPa) | at 1.5 t (755.3 MPa) | Flange held at its underside: web at 0.5 t (97.2 MPa) | at 1.5 t (100.0 MPa) |
|---|---|---|---|---|
| 1 | 4.2 % | 1.3 % | 9.3 % | 0.3 % |
| 3 | 1.1 % | 0.2 % | 2.3 % | 0.03 % |
| 5 | 0.4 % | 0.1 % | 0.6 % | 0.01 % |

With the flange held at its sides, the web carries 12 MPa at 0.5 t, close beside the sharp corner of a joint with 989 MPa in the flange.
There the error is 97, 11 and 12 MPa: **do not use such a low stress close to a highly stressed corner from a coarse mesh.**
There is no weld shape in the model.

**Limits for the stress error at 0.5 t, changed by the owner on 2 January 2027** (decision 354):

| Elements through the plate | Limit in the plan, both plates | Flange: limit now | Flange: measured | Web: limit now | Web: measured |
|---|---|---|---|---|---|
| 1 | 5 % | 5 % | 4.2 % | 10 % | 9.3 % |
| 3 | 2 % | 2 % | 1.1 % | 2.5 % | 2.3 % |

Time: 72 765 unknowns in 1.1 s, and 93 555 in 1.3 s, with all checks (median of five, one thread, AMD64 Family 25 Model 97, Python 3.14.2, NumPy 2.4.6).
