"""Factor math on real data: French motor TPL (freMTPL2freq / freMTPL2sev).

The data is not in the repo. Set FREMTPL_FREQ and FREMTPL_SEV to local copies
of the OpenML ARFF files (datasets 41214 and 41215) to run it; skipped
otherwise. See scripts/crosscheck_fremtpl.py for what each check means.
"""
import os
import sys
from pathlib import Path

import pytest

FREQ, SEV = os.environ.get("FREMTPL_FREQ"), os.environ.get("FREMTPL_SEV")
pytestmark = pytest.mark.skipif(not (FREQ and SEV and Path(FREQ).exists() and Path(SEV).exists()),
                                reason="set FREMTPL_FREQ and FREMTPL_SEV to the freMTPL2 ARFF files")
pytest.importorskip("statsmodels")
pytest.importorskip("glum")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


@pytest.fixture(scope="module")
def report():
    from crosscheck_fremtpl import run

    return run(FREQ, SEV)


def test_files_are_the_published_data(report):
    d = report["data"]
    assert d["policies"] == 678_013 and d["claims_in_freq"] == 36_102 and d["claims_in_sev"] == 26_639
    # Known quirks of this data set, not errors in our code.
    assert d["sev_rows_without_policy"] == 195
    assert d["policies_with_claims_but_no_amounts"] == 9_116


def test_one_way_equals_group_by(report):
    assert report["one_way_area"]["max_diff_vs_groupby"] < 1e-12


@pytest.mark.parametrize("model", ["frequency", "severity"])
def test_minimum_bias_equals_glm_and_glm_fitters_agree(report, model):
    r = report[model]
    assert r["statsmodels_vs_glum_max_abs_coef"] < 1e-8
    assert r["minimum_bias_vs_glm_max_rel"] < 1e-9
    assert r["minimum_bias_base_vs_glm_rel"] < 1e-9


def test_import_and_rebasing_reproduce_every_policy(report):
    r = report["import"]
    assert r["frequency_max_rel_vs_statsmodels"] < 1e-12
    assert r["severity_max_rel_vs_statsmodels"] < 1e-12
    assert r["combined_pp_max_rel_vs_product"] < 1e-12
    assert r["rebased_se_max_abs_diff"] < 1e-12


def test_rater_ties_out_with_manual_rounding(report):
    r = report["rater"]
    assert r["policies"] == 678_013 and r["passed"]
    assert r["share_within_1"] > 0.99 and abs(r["total_difference"]) < 0.001


def test_base_rate_solve_hits_the_target(report):
    assert abs(report["base_rate_solve"]["total_difference"]) < 25  # cents-rounded base on a 20,000-policy sample
