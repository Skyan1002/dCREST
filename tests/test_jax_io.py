"""dcrest.jax: parameter files, released sets, and importing without PyTorch."""
import os
import subprocess
import sys

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)

import dcrest.jax as dj  # noqa: E402
from _jax_data import random_parameters  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RELEASED = os.path.join(ROOT, "camels", "dCREST_CAMELS_v1.0_daymet665.npz")
SAMPLE = os.path.join(ROOT, "examples", "data", "sample_camels.npz")


def test_parameter_file_round_trip(tmp_path):
    ids = ["0101", "0202", "0303", "0404"]
    params = random_parameters(dj.BOUNDS, 4, [10.0, 200.0, 3000.0, 40000.0], dtype=np.float32)
    wide = dict(dj.BOUNDS, fc=(0.0, 150.0))
    cfg = dj.CrestConfig(uh_nstep=20, uh_kmin_h=2.0, bounds=wide)
    path = dj.save_parameters(str(tmp_path / "sets" / "p.npz"), params, ids, config=cfg,
                              metrics={"test_nse": np.array([0.1, 0.2, 0.3, 0.4])},
                              provenance={"forcing": "synthetic"})
    back, meta = dj.load_parameters(path)
    assert list(back) == list(dj.PARAM_NAMES) + ["area_km2"] and list(meta["ids"]) == ids
    for k in back:
        assert back[k].dtype == np.float32 and np.array_equal(back[k], params[k])
    cfg2 = dj.config_from_meta(meta)
    assert cfg2 == cfg and cfg2.bounds["fc"] == (0.0, 150.0)
    assert str(meta["prov_forcing"]) == "synthetic" and meta["format_version"] == 1
    sub, meta_s = dj.load_parameters(path, subset=["0404", "0202"])
    assert list(meta_s["ids"]) == ["0404", "0202"]
    assert np.array_equal(sub["wm"], params["wm"][[3, 1]])
    assert np.array_equal(meta_s["metric_test_nse"], [0.4, 0.2])
    with pytest.raises(KeyError):
        dj.load_parameters(path, subset=["0999"])
    with pytest.raises(KeyError):
        dj.save_parameters(str(tmp_path / "q.npz"), {"wm": params["wm"]}, ids)


@pytest.mark.skipif(not (os.path.exists(RELEASED) and os.path.exists(SAMPLE)),
                    reason="released parameters or the 8-catchment sample not in this checkout")
def test_released_set_reproduces_its_stored_test_skill():
    z = np.load(SAMPLE, allow_pickle=True)
    ids = [str(i) for i in z["ids"]]
    params, meta = dj.load_parameters(RELEASED, subset=ids)
    cfg = dj.config_from_meta(meta)
    assert cfg.uh_kmin_h == 1.0 and cfg.bounds == dj.BOUNDS
    np.testing.assert_allclose(params["area_km2"], z["area_km2"], rtol=1e-6)
    dates = np.array([np.datetime64(str(d)[:10]) for d in z["dates"]])
    run = (dates >= np.datetime64("1986-10-01")) & (dates <= np.datetime64("1999-09-30"))
    score = dates[run] >= np.datetime64("1989-10-01")
    f32 = lambda k: np.asarray(z[k][run], np.float32)                          # noqa: E731
    q = dj.simulate(f32("P_daymet"), f32("tmean"), f32("pet"), params, cfg)
    m = dj.summary(q, z["obs"][run], score)
    np.testing.assert_allclose(m["nse"], meta["metric_test_nse"], atol=1e-4)
    np.testing.assert_allclose(m["kge"], meta["metric_test_kge"], atol=1e-4)


def test_import_does_not_need_pytorch():
    code = ("import sys; sys.modules['torch'] = None; import dcrest, dcrest.jax as dj; "
            "assert dcrest.__version__ and callable(dj.simulate) and callable(dcrest.jax.calibrate); "
            "import pytest\n"
            "with pytest.raises(ModuleNotFoundError, match='PyTorch API'): dcrest.simulate")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        [os.path.join(ROOT, "src")] + os.environ.get("PYTHONPATH", "").split(os.pathsep)))
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
