"""Factor math on four more public motor books (CASdatasets; see scripts/crosscheck_books.py).

Needs statsmodels, glum and pyreadr (``.[crosscheck]``) and either network
access to raw.githubusercontent.com or a cache in CASDATASETS_CACHE. The R
comparison runs only where Rscript is installed. Skipped otherwise.
"""
import sys
from pathlib import Path

import pytest

pytest.importorskip("statsmodels")
pytest.importorskip("glum")
pytest.importorskip("pyreadr")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import crosscheck_books as cb  # noqa: E402

EXPECTED_SIZE = {"beMTPL97": 163_212, "ausprivauto0405": 67_856, "pg15training": 100_021, "swmotorcycle": 62_474}


@pytest.fixture(scope="module", params=list(cb.BOOKS))
def result(request):
    try:
        book = cb.BOOKS[request.param]()
    except OSError as e:  # no network and no cache
        pytest.skip(f"cannot fetch {request.param}: {e}")
    return request.param, cb.run_book(book)


def test_three_fitters_and_minimum_bias_agree(result):
    name, r = result
    assert r["policies"] == EXPECTED_SIZE[name]
    for model in ("frequency", "severity"):
        m = r[model]
        assert m["statsmodels_vs_glum_max_abs_coef"] < 1e-8
        if "statsmodels_vs_R_max_abs_coef" in m:
            assert m["statsmodels_vs_R_max_abs_coef"] < 1e-6  # R stops on relative deviance change
        assert m["minimum_bias_vs_glm_max_rel"] < 1e-9
        assert m["minimum_bias_base_vs_glm_rel"] < 1e-9


def test_import_reproduces_every_policy(result):
    assert result[1]["import_max_rel_vs_statsmodels"] < 1e-12


def test_rater_tie_out(result):
    name, r = result
    assert r["rater_4dp"]["passed"]
    if name == "swmotorcycle":
        # Steep relativities (new bike x young owner x city: premiums up to ~$20,000):
        # a 3-decimal manual misses the model by more than $1 on 2% of policies,
        # and the tie-out says so.
        assert not r["rater_3dp"]["passed"]
        assert 0.97 < r["rater_3dp"]["share_within_1"] < 0.99
    else:
        assert r["rater_3dp"]["passed"]
