"""Regression checks for independent candidate and frozen build identities."""
import importlib.machinery
import importlib.util
from pathlib import Path
import sysconfig

import pytest


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('s0_compiler_metadata_tool', ROOT / 'tools/ci_s0_baseline.py')
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


@pytest.mark.parametrize('changed', (*tool.BUILD_FILES, 'pyproject.toml'))
def test_candidate_compiler_inputs_must_match_its_own_commit(monkeypatch, tmp_path, changed):
    monkeypatch.setattr(tool, 'git_bytes', lambda repo, operation, ref: b'committed\n')
    for name in (*tool.BUILD_FILES, 'pyproject.toml'):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'committed\r\n')
    proof = tool.compiler_proof(tmp_path)
    assert set(proof['candidate_inputs']) == {*tool.BUILD_FILES, 'pyproject.toml'}
    (tmp_path / changed).write_bytes(b'changed')
    with pytest.raises(AssertionError, match='working compiler input changed'):
        tool.compiler_proof(tmp_path)


@pytest.mark.parametrize('fault', ['unbuilt', 'input_changed', 'failed', 'preexisting', 'none'])
def test_frozen_builder_requires_fresh_artifact_and_immutable_sources(tmp_path, monkeypatch, fault):
    root = tmp_path / 'original'
    package = root / 'src/anymesher'
    package.mkdir(parents=True)
    source = package / '_native.cpp'
    source.write_bytes(b'original')
    monkeypatch.setattr(tool.contract, 'FROZEN_INPUTS', {'src/anymesher/_native.cpp': tool.contract.file_hash(source)})
    name = '_native' + sysconfig.get_config_var('EXT_SUFFIX')
    if fault == 'preexisting':
        (package / name).write_bytes(b'candidate binary')

    def supervise(command, cwd, env, out):
        assert cwd == root and command[1:5] == ['-I', '-B', 'setup.py', 'build_ext']
        assert env['ANYMESHER_REQUIRE_NATIVE'] == '1'
        directory = Path(command[-1]) / 'anymesher'
        directory.mkdir(parents=True)
        if fault != 'unbuilt':
            (directory / name).write_bytes(b'compiled original')
        if fault == 'input_changed':
            source.write_bytes(b'changed')
        return dict(status='completed', exit_code=int(fault == 'failed'), cleanup_verified=True,
                    remaining_owned=[], errors=[])

    monkeypatch.setattr(tool, 'supervise', supervise)
    if fault == 'none':
        result = tool.prepare_frozen_extension(root, tmp_path, True)
        assert result['extension'] == {name: tool.contract.file_hash(package / name)}
    else:
        with pytest.raises(AssertionError):
            tool.prepare_frozen_extension(root, tmp_path, True)


def test_source_only_mode_uses_pristine_original_without_build(tmp_path, monkeypatch):
    root = tmp_path / 'original'
    (root / 'src/anymesher').mkdir(parents=True)
    monkeypatch.setattr(tool.contract, 'FROZEN_INPUTS', {})
    assert tool.prepare_frozen_extension(root, tmp_path, False)['extension'] == {}

@pytest.mark.parametrize('fault', ['clean', 'unrelated', 'other_directory', 'pid_reuse', 'argv_changed',
                                   'errors', 'still_running', 'nonzero', 'empty_actions'])
def test_only_contained_msvc_telemetry_is_a_successful_build(monkeypatch, tmp_path, fault):
    monkeypatch.setattr(tool.sys, 'platform', 'win32')
    compiler = tmp_path / 'msvc/cl.exe'
    helper = compiler.parent / 'VCTIP.exe'
    if fault == 'unrelated':
        helper = helper.with_name('other.exe')
    if fault == 'other_directory':
        helper = tmp_path / 'elsewhere/VCTIP.exe'
    argv = [str(helper)]
    action = dict(actual=argv, expected=argv if fault != 'argv_changed' else ['other'],
                  created=10, pid=9)
    terminal = dict(status='descendants_after_root_exit', cleanup_verified=fault != 'still_running',
                    remaining_owned=[], errors=['error'] if fault == 'errors' else [],
                    exit_code=int(fault == 'nonzero'), termination_checks=[] if fault == 'empty_actions' else [action],
                    identities={'3': dict(command=[str(compiler)], created=8),
                                '9': dict(command=argv, created=11 if fault == 'pid_reuse' else 10)})
    assert tool.contract.completed_build(terminal) == (fault == 'clean')
