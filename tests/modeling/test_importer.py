"""Tables as R, SAS, statsmodels and people write them all give back the same model."""
import math

import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")

import numpy as np
import pandas as pd

from ferguson_ratemaking.modeling.fit import ModelSpec, fit
from ferguson_ratemaking.modeling.importer import ImportProblem, check_predictions, import_model, import_models
from ferguson_ratemaking.modeling.terms import Curve, Factor, Fixed, Interaction

R_CSV = '''"","Estimate","Std. Error","z value","Pr(>|z|)"
"(Intercept)",-1.2,0.03,-40,"<2e-16"
"regionB",0.26,0.04,6.5,8e-11
"regionC",-0.22,0.05,-4.4,1e-05
"log(score)",-0.1,0.02,-5,5e-07
"factor(deductible)1000",-0.2,0.03,-6.6,1e-10
'''
SAS = [
    ["Analysis Of Maximum Likelihood Parameter Estimates"], [],
    ["Parameter", "Level1", "DF", "Estimate", "StdErr", "LowerWaldCL", "UpperWaldCL", "ChiSq", "ProbChiSq"],
    ["Intercept", None, 1, -1.2, 0.03, None, None, 1600, "<.0001"],
    ["region", "B", 1, 0.26, 0.04, None, None, 42, "<.0001"],
    ["region", "C", 1, -0.22, 0.05, None, None, 19, "<.0001"],
    ["region", "A", 0, 0, 0, 0, 0, None, None],
    ["deductible", 1000, 1, -0.2, 0.03, None, None, 44, "<.0001"],
    ["deductible", 500, 0, 0, 0, 0, 0, None, None],
    ["Scale", None, 0, 1, 0, 1, 1, None, None]]


def risk(region="A", score=1.0, deductible=500, **kw):
    return {"region": [region], "score": [score], "deductible": [deductible], **{k: [v] for k, v in kw.items()}}


def test_r_table(tmp_path, book):
    path = tmp_path / "freq.csv"
    path.write_text(R_CSV)
    for m in (import_model(path, family="poisson", data=book),
              import_model(path, family="poisson", variables=["region", "score", "deductible"], bases={"region": "A", "deductible": 500})):
        d = 1000 if m.term("deductible").base == 500 else "1000"
        got = m.predict(risk("B", 600.0, d))[0]
        assert got == pytest.approx(math.exp(-1.2 + 0.26 - 0.1 * math.log(600) - 0.2))
        assert m.coefficient_table()[1]["standard_error"] == 0.04
        b = next(r for r in m.relativities("region") if r.level == "B")
        assert (b.standard_error, b.low) == pytest.approx((0.04, math.exp(0.26 - 1.959964 * 0.04)))
        # B against C needs the covariance, which the table does not have
        assert m.relativities("region", ["B"], base="C")[0].standard_error is None


def test_sas_table_in_excel(tmp_path, book):
    openpyxl = pytest.importorskip("openpyxl")
    wb = openpyxl.Workbook()
    wb.active.title = "Notes"
    wb.active.append(["Model documentation"])
    ws = wb.create_sheet("Estimates")
    for r in SAS:
        ws.append(r)
    wb.save(tmp_path / "genmod.xlsx")
    m = import_model(tmp_path / "genmod.xlsx", family="poisson", data=book)
    assert m.term("region").base == "A" and m.term("deductible").base == 500
    assert m.predict(risk("C", deductible=1000))[0] == pytest.approx(math.exp(-1.2 - 0.22 - 0.2))
    with pytest.raises(ImportProblem, match="no sheet 'Freq'"):
        import_model(tmp_path / "genmod.xlsx", family="poisson", sheet="Freq")


def test_plain_relativity_table_with_bands_and_two_coverages(book):
    rows = [["Coverage", "Variable", "Level", "Relativity"]]
    for cov, k in (("BI", 1.0), ("PD", 2.0)):
        rows += [[cov, "Intercept", "", 0.1 * k], [cov, "age", "16-24", 1.8], [cov, None, "25-64", 1.0], [cov, None, "65+", 1.1]]
    got = import_models(rows, family="poisson", data=book)
    assert list(got) == ["BI", "PD"]
    assert got["PD"].predict({"age": [24, 25, 64, 65]}) == pytest.approx([0.36, 0.2, 0.2, 0.22])


@pytest.mark.parametrize("labels", [["[25,65)", "65 and over"], ["25 to under 65", ">= 65"], ["(24,64]", ">64"]])
def test_ways_of_writing_a_band(book, labels):
    rows = [["term", "level", "coefficient"], ["Intercept", "", 0], ["age", labels[0], -0.5], ["age", labels[1], -0.4]]
    m = import_model(rows, family="poisson", data=book)
    assert np.log(m.predict({"age": [24, 25, 64, 65]})) == pytest.approx([0, -0.5, -0.5, -0.4])


def test_round_trip_through_statsmodels(book):
    smf = pytest.importorskip("statsmodels.formula.api")
    import statsmodels.api as sm
    r = smf.glm("claims ~ C(region) * C(deductible) + score + I(score**2) + np.log(age)", book.assign(score=book.score / 100),
                family=sm.families.Poisson(), exposure=book.car_years).fit()
    d = book.assign(score=book.score / 100)
    d["theirs"] = r.predict(d, exposure=np.ones(len(d)))
    m = import_model(pd.DataFrame({"coef": r.params, "std err": r.bse}), family="poisson", data=d)
    assert Interaction in {type(t) for t in m.terms}
    assert check_predictions(m, d, "theirs", tolerance=1e-9).ok


def test_our_own_fit_survives_a_trip_through_a_plain_table(book):
    pytest.importorskip("glum")
    f = fit(ModelSpec.frequency([Factor("region"), Factor("deductible")], "claims", "car_years"), book).model
    table = [["term", "level", "estimate", "std error"]] + [
        [r["term"], r["level"], r["coefficient"], r["standard_error"]] for r in f.coefficient_table()]
    m = import_model(table, family="poisson", data=book)
    np.testing.assert_allclose(m.predict(book), f.predict(book))


@pytest.mark.parametrize("rows,message", [
    ([["a", "b"], [1, 2]], "no heading row"),
    ([["term", "estimate"], ["regionB", 0.2]], "no intercept"),
    ([["term", "estimate"], ["Intercept", 0], ["regionB", 0.2]], "leaves 2 candidates"),
    ([["term", "estimate"], ["Intercept", 0], ["ns(age, 3)1", 0.2]], "spline"),
    ([["term", "estimate"], ["Intercept", 0], ["colourRed", 0.2]], "does not start with any known"),
    ([["term", "level", "estimate"], ["Intercept", "", 0], ["region", "B", "abc"]], "'abc' is not a number"),
    ([["term", "level", "estimate"], ["Intercept", "", 0], ["region", "B", 0.1], ["region", "B", 0.2], ["region", "C", 0.1]], "twice"),
    ([["term", "level", "estimate", "relativity"], ["Intercept", "", 0, 1], ["region", "B", 0.1, 1.5]], "table says 1.5"),
    ([["term", "level", "estimate"], ["Intercept", "", 0], ["age", "16-24", 0.1], ["age", "30-64", 0], ["age", "65+", 0.1]], "leave gaps"),
])
def test_what_cannot_be_read_is_named(book, rows, message):
    with pytest.raises(ImportProblem, match=message):
        import_model(rows, family="poisson", data=book)


def test_prediction_check_finds_the_cause(book):
    pytest.importorskip("glum")
    f = fit(ModelSpec.frequency([Factor("region"), Curve("score")], "claims", "car_years"), book).model
    p = f.predict(book)
    d = book.assign(right=p, shifted=p * 1.05, level=p * np.where(book.region == "C", 1.1, 1.0),
                    left_out=p * np.where(book.deductible == 1000, 0.8, 1.0), total=p * book.car_years)
    assert check_predictions(f, d, "right").ok and check_predictions(f, d, "total", exposure="car_years").ok
    assert "same factor (0.9524)" in check_predictions(f, d, "shifted").diagnosis[0]
    c = check_predictions(f, d, "level")
    assert not c.ok and c.matching == int((book.region != "C").sum())
    assert c.diagnosis[0].startswith("'region' explains 100%") and "C (x0.9091)" in c.diagnosis[0]
    assert "'deductible', which the imported model does not use" in check_predictions(f, d, "left_out").diagnosis[0]
