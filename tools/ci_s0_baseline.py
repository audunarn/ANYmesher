"""Produce one cold six-case frozen-source S0 baseline for this exact CI image.

The frozen native extension is built from its own Git archive when the current
runtime uses native code. The manual Mac diagnostic is a separate entry point.
"""
from __future__ import annotations

import argparse
import importlib.machinery
import importlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import traceback
import zipfile

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS.parent / 'tests'))
import _s0_baseline_contract as contract
from diagnostic_s0_mac import ENV, inventory, supervise, write

# Candidate compiler and adapter inputs checked against its own commit.
BUILD_FILES = (
    'setup.py', 'MANIFEST.in', 'src/anymesher/_native.cpp',
    'src/anymesher/_triangulation_native.hpp', 'src/anymesher/_quality_pipeline_native.hpp',
    'src/anymesher/_native_v2.hpp', 'src/anymesher/_native_t3_storage.hpp',
    'src/anymesher/_exact_probe_native.hpp', 'src/anymesher/_ghost_seed_native.hpp',
    'src/anymesher/_finite_hull_native.hpp', 'src/anymesher/native.py', 'src/anymesher/native_cpp.py',
)

BOOTSTRAP = '''\n\n# start delvewheel patch
def _delvewheel_patch_1_13_0():
    import os
    if os.path.isdir(libs_dir := os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, 'anymesher.libs'))):
        os.add_dll_directory(libs_dir)


_delvewheel_patch_1_13_0()
del _delvewheel_patch_1_13_0
# end delvewheel patch
'''


def git_bytes(root, *args):
    return subprocess.check_output(['git', '-C', str(root), *args], timeout=15)


def lf(body):
    return body.replace(b'\r\n', b'\n')


def compiler_proof(current_repo):
    """Bind each working candidate compiler input to its own revision."""
    rows = {}
    for name in (*BUILD_FILES, 'pyproject.toml'):
        current = git_bytes(current_repo, 'show', 'HEAD:' + name)
        assert lf((current_repo / name).read_bytes()) == lf(current), 'working compiler input changed: ' + name
        rows[name] = contract.hash_bytes(current)
    return dict(candidate_inputs=rows)


def archive_source(repo, ref, output, *extra):
    assert git_bytes(repo, 'rev-parse', ref + '^{commit}').decode().strip() == ref
    body = git_bytes(repo, '-c', 'core.autocrlf=false', 'archive', '--format=zip', ref, 'src', *extra)
    output.mkdir()
    with zipfile.ZipFile(io.BytesIO(body)) as archive:
        for item in archive.infolist():
            path = Path(item.filename)
            assert not path.is_absolute() and '..' not in path.parts
            assert (path.parts[0] == 'src' or path.as_posix() in extra or
                    (item.is_dir() and any(path in Path(name).parents for name in extra)))
        archive.extractall(output)
    return dict(commit=ref, archive_sha256=contract.hash_bytes(body), source=inventory(output / 'src'))


def loader_payload(package_root, current_repo):
    """Verify actual wheel Python against source and declare exactly one known loader patch."""
    patch = ''
    rows = {}
    actual_paths = {p.relative_to(package_root).as_posix(): p for p in package_root.rglob('*.py')}
    source_root = current_repo / 'src' / 'anymesher'
    expected_paths = {p.relative_to(source_root).as_posix(): p for p in source_root.rglob('*.py')}
    assert actual_paths.keys() == expected_paths.keys(), 'actual package Python inventory differs from source'
    for name, path in actual_paths.items():
        actual = lf(path.read_bytes())
        expected = lf(expected_paths[name].read_bytes())
        if name == '__init__.py' and actual != expected:
            assert actual.count(BOOTSTRAP.encode()) == 1, 'unknown wheel loader/bootstrap'
            assert actual.replace(BOOTSTRAP.encode(), b'', 1) == expected, 'wheel differs beyond exact loader patch'
            patch = BOOTSTRAP
        else:
            assert actual == expected, 'wheel Python/source differs: ' + name
        rows[name] = dict(actual_sha256=contract.file_hash(path), source_sha256=contract.file_hash(expected_paths[name]))
    return dict(python_files=rows, bootstrap=patch,
                bootstrap_sha256=contract.hash_bytes(patch.encode()),
                scope='actual native artifact, with explicitly declared loader adaptation; not pure Git source')


def prepare_frozen_extension(root, output, required):
    """Build with the original setup.py and verify every archived input after compilation."""
    pristine = inventory(root)
    package = root / 'src' / 'anymesher'
    assert not any(p.name.startswith('_native') and p.name.endswith(tuple(importlib.machinery.EXTENSION_SUFFIXES))
                   for p in package.iterdir()), 'frozen archive contains an extension'
    assert all(pristine.get(name) == digest for name, digest in contract.FROZEN_INPUTS.items()), 'original compiler inputs differ from pinned Git blobs'
    proof = dict(input_sha256=pristine, extension={}, terminal=None)
    if required:
        build_lib = output / 'build-lib'
        command = [sys.executable, '-I', '-B', 'setup.py', 'build_ext', '--force',
                   '--build-temp', str(output / 'build-temp'), '--build-lib', str(build_lib)]
        env = dict(os.environ, ANYMESHER_REQUIRE_NATIVE='1', ANYMESHER_DISABLE_NATIVE='0')
        terminal = supervise(command, root, env, output / 'build-process')
        assert contract.completed_build(terminal), 'frozen native build failed or cleanup incomplete'
        assert inventory(root) == pristine, 'archived inputs changed during frozen build'
        binary = build_lib / 'anymesher' / ('_native' + sysconfig.get_config_var('EXT_SUFFIX'))
        assert binary.is_file() and not binary.is_symlink(), 'missing frozen build product'
        shutil.copyfile(binary, package / binary.name)
        proof.update(extension={binary.name: contract.file_hash(binary)}, terminal=terminal)
    return proof


def child(config_path):
    config = json.loads(Path(config_path).read_text())
    output = Path(config['output'])
    output.mkdir()
    roots = [Path(config[k]) for k in ('geometry', 'mesher', 'fixtures')]
    before = [inventory(p) for p in roots]
    write(output / 'source-before.json', before)
    assert not any(n.split('.')[0] in ('anygeometry', 'anymesher') for n in sys.modules), 'not a fresh ANY namespace'
    assert all(os.environ.get(k) == v for k, v in ENV.items()), 'effective old-child controls differ'
    sys.path[:0] = list(map(str, roots))
    cases = []
    failure = None
    try:
        import anygeometry
        import anymesher
        fixture = importlib.import_module('test_qf_nurbs_s0_characterisation')
        for module, root in ((anygeometry, roots[0]), (anymesher, roots[1]), (fixture, roots[2])):
            assert Path(module.__file__).resolve().is_relative_to(root.resolve()), 'unexpected child source origin'
        assert contract.runtime_identity() == config['runtime'], 'old child runtime differs'
        geometry_backend = contract.checked_geometry_backend(anygeometry.backend_info())
        assert geometry_backend['effective'] == config['geometry_backend']['effective'], 'old/current geometry backend differs'
        native = contract.native_identity(anymesher)
        assert native['extension'] == config['frozen_extension'] and not native['libraries'], 'unexpected frozen extension payload'
        assert fixture.GOLDEN == contract.HISTORICAL
        from anymesher.native import _run_reference_native_seed
        target = _run_reference_native_seed.__code__
        extension = importlib.import_module('anymesher._native') if native['extension'] else None
        native_function = getattr(extension, 'reference_delaunay', None)
        observations = []
        def observe(frame, event, arg):
            if event == 'return' and frame.f_code is target:
                observations.append(dict(event='reference_seed_result', accepted=arg is not None and arg[0] is not None))
            if event == 'c_call' and native_function is not None and arg is native_function:
                observations.append(dict(event='actual_compiled_reference_delaunay_call'))
        for name in contract.CASES:
            write(output / 'active.json', dict(case=name, completed=len(cases)))
            previous = sys.getprofile()
            observations.clear()
            try:
                sys.setprofile(observe)
                mesh = fixture.build(name)
            finally:
                sys.setprofile(previous)
            body, counts = contract.encode_mesh(mesh)
            assert contract.hash_bytes(body) == fixture.digest(mesh)
            (output / (name + '.bin')).write_bytes(body)
            cases.append(dict(case=name, **counts, bytes=len(body), sha256=contract.hash_bytes(body),
                              native_observations=list(observations)))
            write(output / 'partial-cases.json', cases)
        assert geometry_backend == contract.checked_geometry_backend(anygeometry.backend_info()), 'old geometry backend drift'
        write(output / 'origins.json', dict(geometry=anygeometry.__file__, geometry_backend=geometry_backend,
              mesher=anymesher.__file__,
              fixture=fixture.__file__, extension_origin=str(Path(extension.__file__).resolve()) if extension else None,
              native=native, runtime=config['runtime']))
    except BaseException as error:
        failure = dict(type=type(error).__name__, message=str(error), traceback=traceback.format_exc())
    finally:
        after = [inventory(p) for p in roots]
        write(output / 'source-after.json', after)
        write(output / 'cold-result.json', dict(cases=cases, source_unchanged=before == after, failure=failure))
    return 0 if failure is None and before == after and len(cases) == 6 else 1


def run(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    current_repo = args.mesher_source.resolve()
    geometry_repo = args.geometry_source.resolve()
    old_m_repo = args.old_mesher.resolve()
    old_g_repo = args.old_geometry.resolve()
    proof = compiler_proof(current_repo)
    write(output / 'compiler-proof.json', proof)
    old_g = archive_source(old_g_repo, contract.REFS['geometry'], output / 'old-geometry')
    old_m = archive_source(old_m_repo, contract.REFS['mesher'], output / 'old-mesher',
                           'setup.py', 'pyproject.toml', 'README.md', 'MANIFEST.in', 'docs/LICENSE.md')
    import anygeometry
    import anymesher
    package_root = Path(anymesher.__file__).resolve().parent
    assert Path(anygeometry.__file__).resolve().is_relative_to(geometry_repo / 'src'), 'current geometry origin differs'
    # Wheel mode deliberately binds installed/artifact package source to this checkout, rather than shadowing it.
    payload = loader_payload(package_root, current_repo)
    identity = contract.current_identity()
    if os.environ.get('ANYMESHER_REQUIRE_NATIVE', '').lower() in ('1', 'true'):
        assert identity['native']['extension'], 'required candidate native extension is absent'
    fixtures = output / 'fixtures'
    fixtures.mkdir()
    for name in contract.FIXTURES:
        shutil.copyfile(current_repo / 'tests' / name, fixtures / name)
    fixture_hashes = contract.fixture_identity(fixtures)
    contract.validate_fixture_contract(fixtures)
    old_source = output / 'old-mesher' / 'src'
    frozen_build = prepare_frozen_extension(output / 'old-mesher', output, bool(identity['native']['extension']))
    write(output / 'provenance.json', dict(old_geometry=old_g, old_mesher=old_m, compiler=proof,
          actual_package_loader=payload, frozen_build=frozen_build,
          current_geometry_commit=git_bytes(geometry_repo, 'rev-parse', 'HEAD').decode().strip(),
          current_mesher_commit=git_bytes(current_repo, 'rev-parse', 'HEAD').decode().strip(),
          actual_current_origins=dict(geometry=anygeometry.__file__, mesher=anymesher.__file__)))
    config = dict(geometry=str(output / 'old-geometry' / 'src'), mesher=str(old_source),
                  fixtures=str(fixtures), output=str(output / 'cold'),
                  runtime=identity['runtime'], frozen_extension=frozen_build['extension'], geometry_backend=identity['geometry_backend'])
    write(output / 'child-config.json', config)
    command = [sys.executable] + (['-I'] if sys.flags.isolated else []) + ['-B', str(Path(__file__).resolve()), '--child', str(output / 'child-config.json')]
    env = dict(os.environ, **ENV)
    # No inherited baseline may be mistaken for the one being produced.
    for key in (contract.PATH_ENV, contract.SHA_ENV, contract.REQUIRE_ENV):
        env.pop(key, None)
    terminal = supervise(command, output, env, output / 'process')
    assert contract.completed(terminal), 'cold child did not complete with verified cleanup'
    cold = json.loads((output / 'cold' / 'cold-result.json').read_text())
    assert cold['failure'] is None and cold['source_unchanged'] is True
    expected_sources = dict(old_m['source'])
    expected_sources.update({'anymesher/' + name: digest for name, digest in frozen_build['extension'].items()})
    assert inventory(old_source) == expected_sources, 'frozen mesher differs from archive and independent build'
    assert inventory(output / 'old-geometry' / 'src') == old_g['source'], 'frozen geometry differs from archive'
    assert fixture_hashes == contract.fixture_identity(fixtures), 'cold fixture drift'
    assert identity == contract.current_identity(), 'current runtime/native/source drifted during old child'
    assert fixture_hashes == contract.fixture_identity(current_repo / 'tests'), 'fixture drift'
    assert proof == compiler_proof(current_repo), 'compiler source drift'
    for name in contract.CASES:
        shutil.copyfile(output / 'cold' / (name + '.bin'), output / (name + '.bin'))
    manifest = dict(schema=2, refs=contract.REFS, order=list(contract.CASES), historical_golden=contract.HISTORICAL,
                    identity=identity, frozen_extension=frozen_build['extension'],
                    cold_extension_origin=json.loads((output / 'cold' / 'origins.json').read_text())['extension_origin'],
                    provenance_sha256=contract.file_hash(output / 'provenance.json'), fixtures=fixture_hashes, completed=True, source_unchanged=True,
                    terminal=terminal, cases=cold['cases'],
                    scope='same-runtime frozen-old cold versus current warm represented bytes; not geometric accuracy/native qualification')
    path = output / 'manifest.json'
    write(path, manifest)
    seal = contract.file_hash(path)
    contract.load_packet(path, seal, identity=identity, fixtures=fixture_hashes)
    write(output / 'binding.json', dict(path=str(path), sha256=seal))
    if args.github_env:
        with args.github_env.open('a', encoding='utf8') as stream:
            stream.write(f'{contract.PATH_ENV}={path}\n{contract.SHA_ENV}={seal}\n')
    print(json.dumps(dict(baseline=str(path), sha256=seal, cases=6, cleanup_verified=True)))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--child', type=Path)
    parser.add_argument('--geometry-source', type=Path)
    parser.add_argument('--mesher-source', type=Path, default=TOOLS.parent)
    parser.add_argument('--old-geometry', type=Path)
    parser.add_argument('--old-mesher', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--github-env', type=Path)
    args = parser.parse_args()
    if args.child:
        return child(args.child)
    if not all((args.geometry_source, args.old_geometry, args.old_mesher, args.output)):
        parser.error('all source roots and a fresh output directory are required')
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
