"""Public-data golden test: the RAA triangle from Mack (1993), "Distribution-free
calculation of the standard error of chain ladder reserve estimates", ASTIN
Bulletin 23(2). Reinsurance Association of America general liability data,
accident years 1981-1990, annual ages 12-120 months (losses in $000s).

This is the most widely reproduced chain ladder example in actuarial
literature. Mack's published volume-weighted factors (to 3 decimals) and
total IBNR of 52,135 are reproduced here. Every Schedule P triangle in the
CAS loss reserve database was also cross-checked against the independent
`chainladder` package (see scripts/crosscheck_public_triangles.py).
"""
from conftest import shown
from ferguson_ratemaking.development import (
    Triangle,
    age_to_ultimate,
    chain_ladder_ultimates,
    volume_weighted_average,
)

RAA = Triangle(
    ages=tuple(range(12, 121, 12)),
    rows={
        1981: (5012, 8269, 10907, 11805, 13539, 16181, 18009, 18608, 18662, 18834),
        1982: (106, 4285, 5396, 10666, 13782, 15599, 15496, 16169, 16704),
        1983: (3410, 8992, 13873, 16141, 18735, 22214, 22863, 23466),
        1984: (5655, 11555, 15766, 21266, 23425, 26083, 27067),
        1985: (1092, 9565, 15836, 22169, 25955, 26180),
        1986: (1513, 6445, 11702, 12935, 15852),
        1987: (557, 4020, 10946, 12314),
        1988: (1351, 6947, 13112),
        1989: (3133, 5395),
        1990: (2063,),
    },
)


def _results():
    factors = [volume_weighted_average(RAA, j) for j in range(9)]
    rows = chain_ladder_ultimates(RAA, age_to_ultimate(factors))
    return factors, rows


def test_mack_link_ratios():
    factors, _ = _results()
    mack = [2.999, 1.624, 1.271, 1.172, 1.113, 1.042, 1.033, 1.017, 1.009]
    assert all(shown(f, m, 3) for f, m in zip(factors, mack))


def test_mack_total_ibnr():
    _, rows = _results()
    assert round(sum(r.ibnr for r in rows)) == 52_135
    assert round(sum(r.ultimate for r in rows)) == 213_122


def test_ultimates_by_year():
    _, rows = _results()
    expected = [18834, 16858, 24083, 28703, 28927, 19501, 17749, 24019, 16045, 18402]
    assert [round(r.ultimate) for r in rows] == expected
