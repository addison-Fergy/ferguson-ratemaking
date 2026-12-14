"""Cross-check GLM import and minimum bias against two independent GLM fitters.

Optional: runs only where statsmodels and glum are installed
(``pip install -e ".[crosscheck]"``); CI installs them.

Data: a seeded synthetic motor book (30,000 policies, three rating
variables with correlated levels, Poisson claim counts, varying exposure).
The same checks run on the public French MTPL data (678,013 policies) with
``scripts/crosscheck_fremtpl.py`` / ``tests/test_fremtpl_crosscheck.py``.

Checks:
1. statsmodels (IRLS) and glum (L-BFGS / IRLS) agree on Poisson log-link coefficients.
2. ``glm.relativities_from_coefficients`` + ``base_loss_cost`` rebased to the
   largest-exposure levels reproduces statsmodels' own predictions in every cell.
3. ``classification.minimum_bias`` (multiplicative balance principle) on the
   aggregated cells converges to the same relativities (Mildenhall 1999).
"""
import math

import pytest

np = pytest.importorskip("numpy")
sm = pytest.importorskip("statsmodels.api")
glum = pytest.importorskip("glum")

from ferguson_ratemaking.classification import minimum_bias  # noqa: E402
from ferguson_ratemaking.glm import base_loss_cost, rebase_to_largest, relativities_from_coefficients  # noqa: E402

TRUE = {
    "area": [1.00, 1.15, 1.30, 0.85],
    "age": [1.80, 1.20, 1.00, 0.90, 1.10],
    "veh": [1.00, 1.25, 0.80],
}
BASE_FREQ = 0.08


def synthetic_book(n=30_000, seed=20261210):
    rng = np.random.default_rng(seed)
    area = rng.choice(4, n, p=[0.4, 0.3, 0.2, 0.1])
    # Young drivers concentrate in urban areas and older vehicles: the correlation that distorts one-ways.
    age = np.where(area >= 2, rng.choice(5, n, p=[0.25, 0.25, 0.2, 0.15, 0.15]),
                   rng.choice(5, n, p=[0.08, 0.17, 0.35, 0.25, 0.15]))
    veh = np.where(age <= 1, rng.choice(3, n, p=[0.2, 0.2, 0.6]), rng.choice(3, n, p=[0.5, 0.3, 0.2]))
    expo = rng.uniform(0.1, 1.0, n)
    mu = BASE_FREQ * expo * np.array(TRUE["area"])[area] * np.array(TRUE["age"])[age] * np.array(TRUE["veh"])[veh]
    return area, age, veh, expo, rng.poisson(mu)


def aggregate(area, age, veh, expo, claims):
    cells = {}
    for a, g, v, e, c in zip(area, age, veh, expo, claims):
        x, y = cells.get((a, g, v), (0.0, 0.0))
        cells[(int(a), int(g), int(v))] = (x + e, y + c)
    keys = sorted(cells)
    return keys, np.array([cells[k][0] for k in keys]), np.array([cells[k][1] for k in keys])


def design(keys):
    cols = []
    for a, g, v in keys:
        row = [1.0]
        row += [1.0 if a == i else 0.0 for i in (1, 2, 3)]  # reference area 0
        row += [1.0 if g == i else 0.0 for i in (0, 1, 3, 4)]  # reference age 2
        row += [1.0 if v == i else 0.0 for i in (1, 2)]  # reference veh 0
        cols.append(row)
    return np.array(cols)


@pytest.fixture(scope="module")
def fitted():
    keys, expo, claims = aggregate(*synthetic_book())
    X = design(keys)
    sm_fit = sm.GLM(claims, X, family=sm.families.Poisson(), offset=np.log(expo)).fit(tol=1e-12)
    gl = glum.GeneralizedLinearRegressor(family="poisson", alpha=0, fit_intercept=False, gradient_tol=1e-12)
    gl.fit(X, claims / expo, sample_weight=expo)
    return keys, expo, claims, X, sm_fit, gl


def test_statsmodels_and_glum_agree(fitted):
    *_, sm_fit, gl = fitted
    assert np.allclose(sm_fit.params, gl.coef_, atol=1e-6)


def test_import_reproduces_statsmodels_predictions(fitted):
    keys, expo, _, X, sm_fit, _ = fitted
    b = sm_fit.params
    area = relativities_from_coefficients("area", dict(zip("123", b[1:4])), "0")
    age = relativities_from_coefficients("age", dict(zip("0134", b[4:8])), "2")
    veh = relativities_from_coefficients("veh", dict(zip("12", b[8:10])), "0")
    w = lambda var, n: [sum(e for k, e in zip(keys, expo) if k[var] == i) for i in range(n)]
    tables = [rebase_to_largest(t, [w(v, n)[int(l)] for l in t.levels]) for v, n, t in
              ((0, 4, area), (1, 5, age), (2, 3, veh))]
    base = base_loss_cost(b[0], tables)
    pred = sm_fit.predict(X, offset=np.zeros(len(keys)))
    for k, p in zip(keys, pred):
        ours = base * math.prod(t.as_dict()[str(lv)] for t, lv in zip(tables, k))
        assert ours == pytest.approx(p, rel=1e-10)


def test_minimum_bias_equals_poisson_glm(fitted):
    keys, expo, claims, _, sm_fit, _ = fitted
    cells = [(k, e, c / e) for k, e, c in zip(keys, expo, claims)]
    mb = minimum_bias(cells, [4, 5, 3], [0, 2, 0], tolerance=1e-13, max_iter=10_000)
    b = sm_fit.params
    glm_rel = [[1.0, *np.exp(b[1:4])], [*np.exp(b[4:6]), 1.0, *np.exp(b[6:8])], [1.0, *np.exp(b[8:10])]]
    for ours, theirs in zip(mb.relativities, glm_rel):
        assert ours == pytest.approx(theirs, rel=1e-7)
    assert mb.base_value == pytest.approx(math.exp(b[0]), rel=1e-7)


def test_glm_recovers_true_relativities_within_sampling_error(fitted):
    *_, sm_fit, _ = fitted
    b, se = sm_fit.params, sm_fit.bse
    truth = [math.log(x) for x in (TRUE["area"][1:] + [TRUE["age"][i] / TRUE["age"][2] for i in (0, 1, 3, 4)]
                                    + TRUE["veh"][1:])]
    z = [(bi - t) / s for bi, t, s in zip(b[1:], truth, se[1:])]
    assert max(abs(x) for x in z) < 4


def test_average_minimum_bias_equals_gamma_glm(fitted):
    # Severity: one row per claim, Gamma with log link. The "average" minimum
    # bias with claim-count weights solves the Gamma score equations.
    keys, *_ = fitted
    rng = np.random.default_rng(7)
    n = 20_000
    k = [keys[i] for i in rng.integers(0, len(keys), n)]
    mu = 1500 * np.array([[1.0, 0.9, 1.2, 1.1][a] * [1.3, 1.1, 1.0, 0.95, 1.05][g] * [1.0, 1.4, 0.8][v]
                          for a, g, v in k])
    y = rng.gamma(2.0, mu / 2.0)
    X = design(k)
    fit = sm.GLM(y, X, family=sm.families.Gamma(sm.families.links.Log())).fit(tol=1e-13, maxiter=200)
    cells = {}
    for key, amount in zip(k, y):
        w, s = cells.get(key, (0, 0.0))
        cells[key] = (w + 1, s + amount)
    mb = minimum_bias([(key, w, s / w) for key, (w, s) in cells.items()], [4, 5, 3], [0, 2, 0],
                      tolerance=1e-13, max_iter=10_000, method="average")
    b = fit.params
    glm_rel = [[1.0, *np.exp(b[1:4])], [*np.exp(b[4:6]), 1.0, *np.exp(b[6:8])], [1.0, *np.exp(b[8:10])]]
    for ours, theirs in zip(mb.relativities, glm_rel):
        assert ours == pytest.approx(theirs, rel=1e-8)
    assert mb.base_value == pytest.approx(math.exp(b[0]), rel=1e-8)
