# Measuring mesh generation and repair

Use two clean source checkouts, one interpreter and the same ANYgeometry
provider. Record the commits, Python and NumPy versions, native extension
build, thread limits and effective MCF and TinyAD worker paths. Resolve the
imports in the actual process. An editable install can point to a different
checkout. Optional workers can change the mesh, including the path through
quality recovery.

## Focused measurements

Run [mesher_hotspots.py](../benchmarks/mesher_hotspots.py) from the candidate
checkout against each source tree. In this PowerShell example, `$before` and
`$after` are the two repository roots, `$geometry` is the provider root and
`$evidence` is a new output directory. Both builds should have the same native
capabilities. The local polish probe targets the compiled quality pipeline.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:PYTHONHASHSEED = '17'
$probe = Join-Path $after 'benchmarks/mesher_hotspots.py'
$env:PYTHONPATH = "$before/src;$geometry/src"
python -B $probe --output "$evidence/before.jsonl"
$env:PYTHONPATH = "$after/src;$geometry/src"
python -B $probe --reference "$evidence/before.jsonl" --output "$evidence/after.jsonl"
```

The script checks the reference file for duplicate, missing or inconsistent
controls before starting. A changed warmup stops the comparison before any
timed repeats of that case. Earlier completed rows remain on disk.

The script takes one warmup and seven measurements per case. Setup, result
validation and hashing are outside the timer. The output is opened exclusively
and each completed case is flushed. Check the printed import paths, match the
case names and require equal result digests before comparing medians. Use
`--cases mixed polish` to select individual cases. The single-measurement
option is for debugging.

| Case | Work measured | Comparison |
| --- | --- | --- |
| `connectivity` | Deferred BVH snapshot of 10,000 quads | IDs, coordinates, connectivity and no tree build |
| `quality` | Compatibility report on 4,096 nonplanar quads | Complete public report |
| `s3` | Rejected refinement on protected triangle edges | Admission, attempts and unchanged triangles |
| `mixed` | Physical growth repair of the deep planar spline fixture | UV bytes, trials, fixed nodes and growth |
| `smart` | Smart mapped grid with an oblique constraint | Coordinates, connectivity, constraints and work count |
| `validation` | Native triangle result validation | Canonical cell rows |
| `polish` | Local quality search in an 8,192-triangle mesh | Accepted moves, coordinates, cells and quality report |
| `lattice` | Lattice generation inside a concave boundary with a hole | Ordered points and clearance work |
| `mapped_q4`, `mapped_q8` | Public mapped generation of 6,400 cells | IDs, positions, face grid and connectivity |

## End-to-end measurements

Use [performance_dev.py](../benchmarks/performance_dev.py) for the
registered generation workloads. Keep the case, scale, route, backend,
dependency sources and compiler fixed between commits. Use the seven-sample
mode and separate output paths in each checkout's `reports/performance_dev`.
[performance_before_after.py](../benchmarks/performance_before_after.py)
checks the source commit, provenance, mesh digest, protected associations,
quality and published work before reporting time and peak memory ratios.
Also compare callback counts and the detailed native work records.

For a consumer such as ANYfem, time submission through completed publication.
Validate the active mesh record, numerical quality, raw growth, ownership and
connectivity after the timer stops. Keep runs with and without the optional
workers separate. A job record includes the source model hash, so compare
materialized mesh data as well when a fixture creates a fresh model each time.

Report time changes as `100 × (after / before − 1)`. For a suite of individual
jobs use the ratio of the two summed durations and show slower cases. A
single observation per job cannot establish repeatability. Report separate
medians for focused measurements and public generation. Use the
[development checks and acceptance procedures](TESTING.md) for correctness.
