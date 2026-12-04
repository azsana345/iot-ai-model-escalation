"""The project folder and the configs must be found the same way for every kind of install."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from iotesc.common import paths
from iotesc.common.paths import ROOT, ProjectRootError, find_root, project_path

ROOT_ENV = {k: v for k, v in os.environ.items() if k != "IOTESC_ROOT"}


def test_editable_install_finds_the_checkout():
    assert paths.is_project(ROOT)
    assert (ROOT / "configs/evaluation/official_v1.yaml").is_file()
    assert find_root(env={}) == ROOT


def test_env_variable_wins(tmp_path):
    fake = tmp_path / "proj"
    for m in ("configs", "src/iotesc"):
        (fake / m).mkdir(parents=True)
    (fake / "pyproject.toml").write_text("")
    assert find_root(env={"IOTESC_ROOT": str(fake)}) == fake.resolve()


def test_env_variable_pointing_nowhere_is_an_error(tmp_path):
    with pytest.raises(ProjectRootError, match="IOTESC_ROOT"):
        find_root(env={"IOTESC_ROOT": str(tmp_path)})


def test_testbed_container_layout(tmp_path):
    app = tmp_path / "app"
    (app / "src/iotesc/common").mkdir(parents=True)
    assert find_root(env={}, here=app / "src/iotesc/common/paths.py", cwd=tmp_path) == app.resolve()


def test_testbed_image_imports(tmp_path):
    # the same with the real code, run the way the containers run it (PYTHONPATH=/app/src, cwd /app)
    app = tmp_path / "app"
    shutil.copytree(ROOT / "src/iotesc", app / "src/iotesc", ignore=shutil.ignore_patterns("__pycache__"))
    r = subprocess.run([sys.executable, "-c", "import iotesc.gateway.app, iotesc.common.paths as p; print(p.ROOT)"], cwd=app,
                       env=ROOT_ENV | {"PYTHONPATH": str(app / "src")}, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-800:]
    assert Path(r.stdout.splitlines()[-1]) == app


def test_installed_copy_uses_the_current_folder(tmp_path):
    # a package file far away from the project, as in site-packages
    here = tmp_path / "venv/lib/python3.12/site-packages/iotesc/common/paths.py"
    assert find_root(env={}, here=here, cwd=ROOT / "configs") == ROOT


def test_installed_copy_outside_the_project_says_what_to_do(tmp_path):
    here = tmp_path / "venv/lib/python3.12/site-packages/iotesc/common/paths.py"
    with pytest.raises(ProjectRootError, match="set IOTESC_ROOT"):
        find_root(env={}, here=here, cwd=tmp_path)


def test_missing_config_gives_a_clear_message():
    with pytest.raises(FileNotFoundError, match="configuration file not found"):
        project_path("configs/evaluation/does_not_exist.yaml", "configuration file")


def test_absolute_paths_are_kept():
    p = ROOT / "configs/evaluation/official_v1.yaml"
    assert project_path(str(p)) == p


def _run_installed_copy(tmp_path, cwd, env_extra=None):
    site = tmp_path / "site-packages"
    shutil.copytree(ROOT / "src/iotesc", site / "iotesc", ignore=shutil.ignore_patterns("__pycache__"))
    env = ROOT_ENV | {"PYTHONPATH": str(site)} | (env_extra or {})
    code = ("import iotesc.official.eval_ml as m, iotesc.common.paths as p; "
            "print(p.ROOT); print(p.project_path('configs/evaluation/official_v1.yaml'))")
    return subprocess.run([sys.executable, "-c", code], cwd=cwd, env=env, capture_output=True, text=True, timeout=120)


def test_non_editable_install_run_from_the_project(tmp_path):
    r = _run_installed_copy(tmp_path, ROOT)
    assert r.returncode == 0, r.stderr
    root, cfg = r.stdout.splitlines()          # one path per line: the folder name may contain spaces
    assert Path(root) == ROOT and Path(cfg) == ROOT / "configs/evaluation/official_v1.yaml"


def test_non_editable_install_run_elsewhere_fails_clearly(tmp_path):
    r = _run_installed_copy(tmp_path, tmp_path)
    assert r.returncode != 0 and "cannot find the project folder" in r.stderr


def test_non_editable_install_with_env_variable(tmp_path):
    r = _run_installed_copy(tmp_path, tmp_path, {"IOTESC_ROOT": str(ROOT)})
    assert r.returncode == 0, r.stderr
    assert Path(r.stdout.splitlines()[0]) == ROOT


@pytest.mark.parametrize("p", ["results/official", "results/official/metrics", "results/supplementary",
                               "datasets/IoT-AI-Escalation-Dataset-v1.0/data", "results/cross_platform/macbook", "reproduction_inputs"])
def test_tools_refuse_to_write_over_reported_results(p, monkeypatch):
    monkeypatch.delenv("IOTESC_ALLOW_OFFICIAL_WRITE", raising=False)
    with pytest.raises(SystemExit, match="protected"):
        paths.guard_output(p)


def test_reproduced_folder_is_allowed(tmp_path):
    assert paths.guard_output("reproduced/analysis/x") == ROOT / "reproduced/analysis/x"
    assert paths.guard_output(tmp_path) == tmp_path.resolve()


def test_evaluation_tools_have_no_default_output():
    # a forgotten --out used to mean results/official
    for m in ("eval_ml", "eval_auth", "adversarial", "supplementary", "reproducibility"):
        r = subprocess.run([sys.executable, "-m", f"iotesc.official.{m}", *(["templates"] if m == "supplementary" else [])],
                           cwd=ROOT, capture_output=True, text=True, timeout=120)
        assert r.returncode != 0 and "--out" in r.stderr, m
