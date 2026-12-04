"""The run record must describe the machine truthfully and must never replace an earlier record."""
import json
import sys

import pytest

from iotesc.official import run_record


def test_start_and_finish(tmp_path):
    run_record.main(["start", "--out", str(tmp_path), "--command", "reproduce.sh analysis", "--reference", "results/official"])
    r = json.loads((tmp_path / "run_record.json").read_text())
    assert r["exit_status"] is None and r["completed_at"] is None and r["comparison_reference"] == "results/official"
    keys = ("os", "machine", "python", "packages", "blas_lapack", "openmp", "threads", "dataset_manifest_sha256", "config_sha256")
    for k in (*keys, "started_at"):
        assert k in r
    assert r["packages"]["numpy"] and r["dataset_manifest_sha256"]
    run_record.main(["finish", "--out", str(tmp_path), "--exit", "3"])
    r = json.loads((tmp_path / "run_record.json").read_text())
    assert r["exit_status"] == 3 and r["completed_at"]


def test_a_second_start_does_not_overwrite(tmp_path):
    run_record.main(["start", "--out", str(tmp_path), "--command", "x"])
    with pytest.raises(FileExistsError):
        run_record.main(["start", "--out", str(tmp_path), "--command", "y"])


def test_blas_is_identified_on_this_machine():
    env = run_record.environment()
    assert env["numeric_build"]["status"] == "read", env["numeric_build"]
    if sys.platform == "darwin" and not env["blas_lapack"]:
        assert env["numeric_runtime"]["status"] == "no BLAS/LAPACK library reported"
        assert env["blas"]["source"] == run_record.BUILD and env["blas"]["threads"].startswith("unknown")
        assert "accelerate" in json.dumps(env["numeric_build"]).lower(), env["numeric_build"]
    else:
        assert env["blas_lapack"], "threadpoolctl should see the BLAS that numpy and scipy load"
        assert all("internal_api" in x and isinstance(x["num_threads"], int) for x in env["blas_lapack"])
        assert env["blas"]["source"] == run_record.RUNTIME and env["blas"]["library"] != "unknown"
    assert "numeric_libraries_error" not in env, env.get("numeric_libraries_error")


ACC = {"name": "accelerate", "found": True, "version": "unknown", "detection method": "system"}
OB = {"name": "scipy-openblas", "found": True, "version": "0.3.31.dev", "detection method": "pkgconfig"}
ACCELERATE = {"Build Dependencies": {"blas": ACC, "lapack": ACC}}
OPENBLAS = {"Build Dependencies": {"blas": OB, "lapack": OB}}
OMP_ONLY = [{"user_api": "openmp", "internal_api": "openmp", "num_threads": 8, "filepath": "/x/libomp.dylib"}]
OPENBLAS_RT = [{"user_api": "blas", "internal_api": "openblas", "version": "0.3.31.dev", "num_threads": 1, "threading_layer": "pthreads",
                "architecture": "neoversen1", "filepath": "/x/libscipy_openblas.so"}] + OMP_ONLY


def boom():
    raise RuntimeError("cannot inspect")


def test_accelerate_seen_only_in_the_build_configuration():
    # what the MacBook gave: no BLAS at runtime, Accelerate in the numpy and scipy builds
    x = run_record.numeric_libraries(info=lambda: OMP_ONLY, configs={"numpy": lambda: ACCELERATE, "scipy": lambda: ACCELERATE})
    assert x["blas_lapack"] == [] and x["numeric_runtime"]["status"] == "no BLAS/LAPACK library reported"
    assert x["blas"] == {"library": "Apple Accelerate", "source": run_record.BUILD, "threads": "unknown (not reported at runtime)"}
    assert x["numeric_build"]["scipy"]["lapack"]["version"] == "unknown"          # as numpy/scipy report it, never filled in
    assert x["openmp"][0]["num_threads"] == 8 and "error" not in x


def test_openblas_seen_at_runtime_wins_and_keeps_its_threads():
    x = run_record.numeric_libraries(info=lambda: OPENBLAS_RT, configs={"numpy": lambda: OPENBLAS, "scipy": lambda: OPENBLAS})
    assert x["blas"] == {"library": "OpenBLAS", "source": run_record.RUNTIME, "threads": [1]}
    nb = {"name": "scipy-openblas", "version": "0.3.31.dev"}
    assert x["numpy_build"] == {"blas": nb, "lapack": nb}


def test_a_runtime_failure_is_recorded_not_hidden():
    x = run_record.numeric_libraries(info=boom, configs={"numpy": lambda: ACCELERATE, "scipy": lambda: ACCELERATE})
    assert x["blas_lapack"] is None and x["openmp"] is None                          # null: not read, which is not "none loaded"
    assert x["numeric_runtime"]["status"].startswith("failed: RuntimeError") and "runtime: failed" in x["error"]
    assert x["blas"]["library"] == "Apple Accelerate" and x["blas"]["threads"].startswith("unknown")


def test_nothing_readable_gives_unknown():
    def no_dicts():
        raise TypeError("show_config() got an unexpected keyword argument 'mode'")
    x = run_record.numeric_libraries(info=boom, configs={"numpy": no_dicts, "scipy": no_dicts})
    assert x["blas"] == {"library": "unknown", "source": None, "threads": "unknown"}
    assert x["numeric_build"]["status"] == "not available" and x["numeric_build"]["numpy"].startswith("failed: TypeError")
    assert "runtime: failed" in x["error"] and "build: not available" in x["error"]


def test_finish_records_the_comparison_result(tmp_path):
    run_record.main(["start", "--out", str(tmp_path), "--command", "x"])
    (tmp_path / "comparison_vs_results_official.json").write_text(json.dumps(
        {"reference": "results/official", "result": "DIFFERENT", "metric_differences": 3, "final_prediction_differences": 0,
         "prediction_score_differences": 5, "failures": []}))
    run_record.main(["finish", "--out", str(tmp_path), "--exit", "0"])
    r = json.loads((tmp_path / "run_record.json").read_text())
    assert r["exit_status"] == 0 and r["comparisons"][0]["result"] == "DIFFERENT" and r["comparisons"][0]["metric_differences"] == 3
