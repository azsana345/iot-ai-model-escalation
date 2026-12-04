"""How the scripts read the comparator's exit status (scripts/compare_status.sh)."""
import re
import shutil
import subprocess

import pytest

from iotesc.common.paths import ROOT

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def compared(mode, rc, require_same=False):
    env = {"PATH": "/usr/bin:/bin"} | ({"IOTESC_REQUIRE_SAME": "1"} if require_same else {})
    r = subprocess.run(["bash", "-c", f'. scripts/compare_status.sh; compared {mode} {rc} "test"'], cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=30)
    return r.returncode, r.stdout + r.stderr


@pytest.mark.parametrize("mode,rc,want,text", [
    ("reference", 0, 0, "the same within the tolerance"),
    ("reference", 3, 0, "complete and valid"),            # another machine: a result, not an error
    ("reference", 4, 4, "INVALID OR INCOMPLETE"),
    ("reference", 2, 2, "COULD NOT START"),
    ("reference", 1, 1, "STOPPED WITH AN ERROR"),
    ("reference", 125, 125, "STOPPED WITH AN ERROR"),     # docker run itself failed
    ("repeat", 0, 0, "the same within the tolerance"),
    ("repeat", 3, 3, "REPEATABILITY CHECK FAILED"),       # same environment twice: any difference fails
    ("repeat", 4, 4, "INVALID OR INCOMPLETE"),
])
def test_exit_status_meaning(mode, rc, want, text):
    code, out = compared(mode, rc)
    assert code == want and text in out, out


def test_require_same_turns_differences_into_a_failure():
    code, out = compared("reference", 3, require_same=True)
    assert code == 3 and "IOTESC_REQUIRE_SAME=1" in out


def test_no_comparison_is_silenced():
    for f in ("scripts/reproduce.sh", "scripts/reproduce_official.sh", "scripts/analysis_docker.sh"):
        text = (ROOT / f).read_text()
        for line in text.splitlines():
            if "iotesc.official.compare_results" in line and not line.lstrip().startswith("#"):
                assert "|| true" not in line and re.search(r"\|\| (rc|c)=\$\?", line), (f, line)
        assert ". scripts/compare_status.sh" in text, f


def test_docker_thread_check_cannot_pass_on_empty_lists():
    text = (ROOT / "scripts/analysis_docker.sh").read_text()
    assert "check('BLAS/LAPACK seen at runtime', len(blas) > 0" in text
    assert "check('OpenMP seen at runtime', len(omp) > 0" in text
    assert "bool(blas) and bool(omp) and all(" in text
