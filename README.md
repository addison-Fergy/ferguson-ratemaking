# ferguson-ratemaking (v0.1, starter)

Deterministic implementations of the calculations in a P&C overall rate level
indication, following *Basic Ratemaking*, 5th ed. (Werner & Modlin, CAS 2016).
Pure Python, no runtime dependencies.

**Status: pre-actuarial-review.** Every function should be checked by a
credentialed pricing actuary before a customer relies on it.

## What is here

| Module | Calculations | Textbook |
| --- | --- | --- |
| `exposure` | written, earned, unearned, in-force premium and exposure | ch. 4-5 |
| `onlevel` | rate level indices, parallelogram method (any term, CY or PY) | ch. 5 |
| `trend` | exponential / linear fits, trend factors, trend periods, two-step premium and loss trend | ch. 5-6 |
| `development` | triangles, link ratios, simple / volume-weighted / geometric / ex-hi-lo averages, CDFs, chain ladder, BF | ch. 6 |
| `losses` | excess (large) loss factor, ULAE ratio, non-modeled cat provision | ch. 6 |
| `expenses` | premium-based and exposure-based expense projection, permissible loss ratio | ch. 7 |
| `indication` | loss ratio method (full exhibit), pure premium method | ch. 8 |
| `credibility` | classical standard, square-root rule, Buhlmann, trended present rates complement | ch. 12 |
| `implementation` | average differential change, offbalance, proposed base rate, minimum premium offset | ch. 14 |
| `audit` | `Selection` (judgment value + source + rationale), `Step` (audit trail line) | |
| `rounding` | half-up rounding that matches exhibits and Excel | |

## See it work

```
pip install -e .
python examples/appendix_a_auto.py
```

Prints the textbook's Appendix A auto indication, row by row, ending at -6.2%.
Selections are marked in the script; change one and rerun.

## Run the tests

```
pip install -e ".[dev]"
pytest
```

94 tests. `tests/golden/` rebuilds textbook tables from their printed inputs
and checks the printed outputs:

| Worked example (W&M 5th ed.) | Line | Result |
|---|---|---|
| Appendix A | Personal auto | Exact, indication -6.2% |
| Appendix B | Homeowners (pure premium) | Exact, indicated base rate $850.76 |
| Appendix C | Medical malpractice (BF, credibility) | Exact, credibility-weighted 41.6% |
| Appendix D | Workers comp (loss cost filing) | Exact, industry +10.8%, company +7.5% |
| Appendix E | Rating factor relativities | Within 0.1% (one class +1.2% vs printed +1.1%) |
| Mack (1993) RAA triangle | General liability reserving | Exact, total IBNR 52,135 |
| Real filing: Assurant Choice Homeowners, CA (SERFF ASPX-132197145) | Homeowners, CA prior approval | Trend, development, cat, credibility exact; on-level within 0.0002; CA max/min permitted premium within 0.03% |

`california.py` implements the 10 CCR §2644 prior approval formula (max/min permitted
earned premium, investment income and profit factors, credibility complement).

Textbook exhibits compute from *displayed* (rounded) intermediates, so the
tests pass `decimals=` where an exhibit rounds. With full precision the
answers move by a few cents or a tenth of a point.

`tests/test_unit_properties.py` checks invariants, for example that the
parallelogram method equals extension of exposures on a uniformly written book.

`scripts/crosscheck_public_triangles.py` (optional, needs `chainladder`)
compares the chain ladder against the independent `chainladder` package on
758 CAS Schedule P triangles (exact agreement) and backtests one year of
development: predicting the hidden 1997 diagonal from 1988-1996 data lands
within 5% for about 95% of private passenger auto companies and about half
of other liability companies.

## Rules this codebase follows

1. **Pure functions.** No I/O, no clock, no randomness, no global state.
2. **Judgment is a parameter.** Selected trends, LDFs, tail, profit
   provision, credibility standard, expense splits are always arguments,
   ideally `Selection` objects carrying source and rationale.
3. **Rounding is a parameter.** Full precision by default. Exhibits round
   intermediate values (indices, link ratios, factors) and apply the rounded
   numbers; reproduce that with `decimals=` so filings can be replicated to
   the dollar. Never use Python's `round()` for exhibit values.
4. **Results carry their intermediates.** Multi-step functions return frozen
   dataclasses with every intermediate value and `Step` audit lines.
5. **Every function has a golden test** citing the textbook table or a public
   filing exhibit it reproduces.

## Lessons from replicating the textbook

- W&M averages *displayed* link ratios (Table 6.12: 1.30 vs 1.29 at full precision).
- W&M fits trends to *displayed* frequencies (Table 6.14: 4-point frequency -1.5% vs -1.4%).
- Appendix A rounds cumulative rate level indices to 4 places at each step (1.1857 vs 1.1855).
- Appendix A multiplies the displayed current and projected premium trend factors (2012: 1.1116 vs 1.1115).

These are exactly the differences a regulator or customer will notice when
Ferguson replicates a filing, so they are encoded as explicit conventions.

## Adding a calculation

1. Write the formula, inputs (data vs selection), output and textbook page in the docstring.
2. Add a golden test in `tests/golden/` with the textbook's printed inputs and outputs.
3. Only then implement. Match to the displayed precision; document any rounding convention.
