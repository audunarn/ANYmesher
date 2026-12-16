# S0 frozen-source baseline in CI

`tools/ci_s0_baseline.py` meshes six fixed faces (planar, cylinder, cone, ruled, coons, native NURBS) twice on
the same CI runtime. The first run uses a frozen old source: ANYgeometry and ANYmesh at the refs in
`tests/_s0_baseline_contract.py::REFS`. The second run uses the current source. The tests in
`tests/test_qf_nurbs_s0_characterisation.py` and `tests/test_worker_isolation.py` then compare the current
bytes with that sealed baseline. The cold run uses the original mesher
`aa19c0fa6b796a0d7cb1793a87840f52899dfa24` and geometry `f645523`. When the candidate
loads an extension, the producer compiles the original Git archive with that interpreter and
the original setup.py, in a separate build directory. It verifies the archived inputs after
compilation, hashes the resulting extension and checks the loaded binary in the cold child.
Full CI requires the compiled candidate and original on every S0 leg. Local source-only candidates exercise the original source-only route. The producer verifies the
candidate compiler inputs against its checkout and binds the installed candidate package,
wheel loader and native payload to the warm comparison.

## Result handling (owner decision 2026-11-25)

The S0 steps run in both full profiles (`pytest` matrix and `wheel-full-linux`). None of them can stop a test
leg:

- The frozen-source checkouts (`.s0-old-geometry`, `.s0-old-mesher`) have `continue-on-error`. If one fails, the
  S0 step is skipped and the outcome is `skipped`. The current-source checkouts stay required.
- The S0 step has `continue-on-error` and writes its baseline binding to `s0-binding.env`, never to the job
  environment.
- `tools/ci_s0_report.py` always runs before pytest, and it is the only S0 step that can fail the leg. First it
  kills every S0 process still running and fails if one survives. Then it exports the binding together with
  `ANYMESHER_REQUIRE_S0_BASELINE=1`, but only after a successful outcome and a well-formed binding. Otherwise
  it exports `ANYMESHER_S0_BASELINE_UNAVAILABLE=<outcome>`. It writes the outcome to the job summary, and a
  warning for anything but success.
- With `UNAVAILABLE` set, the S0 byte comparisons are skipped with that reason and every other test runs. A
  partial binding, or a required but unavailable baseline, still fails.
- The evidence upload has `continue-on-error`.

The build supervisor requires exit zero, an empty owned process tree and no supervision errors.
On Windows it can also accept its verified termination of the MSVC compiler's adjacent VCTIP
telemetry helper after compiler exit. It verifies the registered PID, creation time and exact
command for every such termination. The cold mesh child still requires normal completion.

Containment is best effort against our own producer (owner decision 2026-11-25). The reporter finds S0
processes by the inherited `ANYMESHER_S0_OWNER` token, by S0 markers on the command line and by descendants,
and it rescans until two consecutive scans a second apart are empty. A process that forks and exits inside the
`psutil` snapshot window on two scans in a row is not guaranteed to be seen. Follow-up: run the S0 step under
OS-level containment (a process group on Linux/macOS, a Job object on Windows) and verify that it is empty
before pytest.

## Whole-suite legs and failed test ids (owner standing approval 2026-11-26)

The full-profile pytest legs (`pytest` matrix and the installed wheel in `wheel-full-linux`) run without
`--maxfail` and with `--continue-on-collection-errors`. A pre-existing failure would otherwise stop every leg at
its first failure and hide the rest of the Linux and macOS tests. After pytest, `tools/ci_failed_ids.py` runs
(`if: always()`). It writes the failed and errored test ids, in pytest's `file::name` form,
to the job summary and to `failed-test-ids.txt` (`installed-failed-test-ids.txt`). Those files are uploaded with
the JUnit results. A collection error is listed by its module path, and an internal error as `INTERNALERROR`. The
first line is `# report: ok, <n> failed`. It is `# report: unreadable (...)` when the JUnit file is missing or
malformed, and `# report: incomplete (...)` when it is not a complete pytest report. That covers another root
element, no test case, or a `<testsuite>` whose declared `tests`/`failures`/`errors` differ from its cases.

Reporter contract (owner standing approval 2026-11-26): best-effort parsing of our own pytest JUnit output. An
unreadable or incomplete report fails the reporter step, and so the leg, because the leg cannot be compared by
test id. Otherwise the step passes and pytest's exit status decides the leg. Write errors are warnings. The CI
contract test pins each whole-suite pytest command exactly. A change to selection or stopping options (`-x`,
`-k`, a second pytest step) therefore fails the contract and needs a reviewed contract change.

A red leg is judged by comparing its list with the same leg of a `main` run that used these same whole-suite
commands. A run from before this change stopped at its first failure, so it is not a baseline. The first
whole-suite dispatch on `main` after this change is the baseline for the PRs that follow. A PR that changes no
library code, such as this one, is compared with the local whole-suite run of `main`, and with the failures of
`main`'s own dispatch.

The full matrix runs only on `workflow_dispatch`, the weekly schedule and release tags. Pull requests run the
smoke jobs only. Dispatch the workflow on the PR branch to see the S0 result and the Linux/macOS legs.

## Reference ownership

The six historical cases and frozen commits remain fixed across candidate compiler changes.
The full CI retains the archive identity, build-process evidence, separate extension hashes,
six raw face outputs and warm-runtime binding. The manual Mac diagnostic has its own refs.
