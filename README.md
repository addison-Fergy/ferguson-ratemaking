# ferguson-ratemaking

The calculation engine for a P&C rate filing. It takes a carrier's data to an
indication, a proposed rating plan, the effect on customers and the filing
exhibits, with every judgment named, explained and approved. The same inputs
always give the same numbers, and a finished run can be saved and replayed.

It writes the filing's documents too: the state's own forms, a memorandum in Word
and exhibits in Excel. It has no screens and no AI, and it does not read a
carrier's documents. Those belong around it. The methods follow *Basic Ratemaking*, 5th ed. (Werner & Modlin, CAS
2016), and go beyond it where a filing needs more.

**Status: not yet reviewed by an actuary.** A credentialed pricing actuary should
check the methods, and a filing expert the state rules, before a customer relies
on them.

New to the code? Read [docs/GUIDE.md](docs/GUIDE.md) first.

## What is here

### The filing run

| Module | What it covers | Textbook |
| --- | --- | --- |
| `data` | standard tables for policy transactions, claims, claim transactions, expenses, rate changes and summaries; saved column and code mappings per carrier; earned premium and exposure from endorsements and cancellations; triangles, counts, capped losses and trend series from claim transactions as of any date; data checks written as data with an exceptions report; ties to outside totals; triangle diagnostics and outlier screens. | ch. 3-6 |
| `data.summary`, `run.readiness` | the same filing run from yearly premium, loss triangles and quarterly totals instead of detailed records, or a mix; totals that cannot support a step are refused with the file that would. `readiness` lists what the files at hand are enough for, what is missing, and what each further file adds | ch. 3-6 |
| `run` | one filing run from raw tables to a balanced proposed plan: data checks, premium at current rates by policy (parallelogram beside it), development, trend, expenses, loads, indication, credibility and filed change by coverage, base rates and customer impact. Each result is cached by the content of what it uses, so a changed judgment recomputes only what follows from it. Choices carry source, reason and alternatives; runs can be compared, tested for sensitivity, saved and replayed to the same numbers | ch. 5-8, 12, 14 |
| `run` defaults | the starting loss trend: every separate quarter up to 8 years, weighted by claims, with seasons; severity plus a quarter of the frequency change (from claims reported, where they are known); quarters that miss older claims left out; credibility weighted with the industry's trend (`industry_losses` table), or with the book's other coverages without one. A person has to choose when the data is noisy, or when the last three years or the industry sit more than 5 points from it. The rolling 6 to 20 point fits stay on offer. An expense rule can take a fixed share by coverage, or spread fixed dollars by exposure |
| `run.growth` | the premium trend, fitted to average premium at current rates over up to 8 years of separate quarters with seasons, with 6 to 24 point rolling fits on offer. For California, every pair of loss and premium trends the state allows (8 to 24 rolling points, the same number for both, partly credible ones weighted with the industry at a 6,000 claim standard), the change each gives, and a recommendation with reasons: the allowed pair closest to the engine's own estimate net of premium. On 20 real filings no rule predicted growth well, so it is a starting point to be judged | beyond |
| years, fees and warnings | years may end in any month (read from the triangles, or `Settings.year_begins`), may differ by coverage, and are named for the year they end in. A `fees` table adds fees to premium untrended. California defaults to three-year volume weighted development and 3,000 claims for full credibility without claims closed for nothing, and needs no expense table. `run.concerns` lists only trends whose other readings move the overall change by 2 points or more, largest first; `run.small_concerns` has the rest | ch. 4-8 |
| `run.misses` | California personal auto: the band past recommendations leave round a new one, in place of trend warnings. 165 coverages of 20 public filings (10 carrier groups) were cut one and two years short and compared with what followed; the band holds the outcome eight times in ten, also for carriers left out when it is built (76% to 78%). The whole-filing band rests on 20 cases and says so. Every miss is in `run/data/past_misses.json` | beyond |
| `run.coverage`, `exhibits.coverage` | one coverage's growth decision as plain data: the allowed growth rates, the change each gives and its effect on the whole filing, the band, history, industry, the carrier's notes, and who chose and approved what. The worksheet is for the people deciding and is not filed | beyond |
| `run.industry`, `run.context` | bundled California industry losses by quarter (BI, PD, comprehensive and collision, 2016 to early 2026, each row with the public filing it came from) and how far they lag the carrier's data; notes from the carrier that sit beside a growth rate, move no number and reopen its approval | ch. 6 |
| `data.reports`, `data.repair`, `plan.charged` | a carrier's own summaries, given beside the detail or as `loss_report@name` and `premium_report@name`, compared by coverage and year, with the likely cause of a gap (quota share, units, claim expenses, catastrophes, older claims missing); exact copies of claims taken out on request; the in-force book priced on the manual and compared with the `charged_premium` table, naming the page and values that explain a difference. New rates wait until the manual agrees or someone accepts the gap | beyond |
| `run.methods` | other indication methods in the run: pure premium with fixed expense per exposure and an outside pure premium as complement, and California's permitted range (10 CCR 2644) with its own complement and a flag for a filed change outside it; modeled catastrophe loss, net cost of reinsurance and a target-return profit provision as inputs; tests of every fitted trend on years that do not overlap | ch. 7, 8, App. B, and beyond |
| `run.department` | California's published figures for private passenger auto (efficiency standard, leverage factor, reserves ratios, yields, tax rates), bundled with their dates from the 9/15/2026 rate template and the November 2026 yields. With the company's own answers they give each coverage's formula inputs, the same as the Department's workbook to nine digits. Newer yields are read from the Department's `bondYields.xlsx`, and a run says when its yields are out of date | beyond |
| California starting points | years of data follow 10 CCR 2642.6 for each coverage (the rule gives the filed number for all 31 coverages tested); the filed change waits for a person, with the highest permitted change standing in on drafts | beyond |
| `data.plausibility` | questions about data that is valid row by row: no catastrophe marked, every coverage's average claim dropping by one share at once (reinsurance), no claim closed without payment, Comprehensive and Collision swapped. Of 61 planted errors one now passes without a word on a 1,500-policy book, against four before: losses net of a quota share, which so few claims cannot show, so a run without a `loss_report` lists that as unchecked | beyond |
| `run.factors` | factor selection inside the run: indicated factors for any rating table from a fitted model, an imported model or a one-way analysis, beside the current ones; a selection with reasons, set for a whole table or row by row; the proposed plan, base rates, customer impact and exhibits follow | ch. 9-10, 14 |
| `run.approvals`, `exhibits.final` | approval of every judgment, setting, accepted data error and new table by name, tied to the number and its evidence, so a change to either reopens it. `run.decisions()` lists what the engine started from, who chose and approved each judgment and why, and `run.history(item)` keeps choices and approvals that no longer stand; a final package only when all are approved, the documents agree, every stray factor has a reason and California's range is met. The list of documents a state asks for, with sources, set beside what the engine has made: California personal auto so far | beyond |
| `exhibits` | filing exhibits as data (columns with their own rounding, totals, footnotes), current and proposed rate pages with changes marked, factor support with flags, rate impact in 5% buckets with reasons, ten sample risks worked in full, off-balance, state requirements with sources and check dates, NAIC predictive model checklist, and one check that every document shows the same numbers | ch. 14 and beyond |

### California documents

Install with `pip install -e ".[documents]"`. PDF output and the checks against the state's formulas need LibreOffice.

| Module | What it covers |
| --- | --- |
| `documents.california` | `prepare(run, blanks, answers)` fills in and drafts a whole rate filing: the application, rate template, Standard Exhibits, stacked rate change form, memorandum and exhibits. `.write(folder)` saves them, `.missing` lists what is still needed and whether the carrier or we supply it, `.check()` compares every number across documents, and `.disagreements(run)` compares the state's own formulas with the engine |
| `forms` | the Department's workbooks, filled in cell by cell. Only unlocked cells are written; formulas, macros and locked cells stay as they were, which `altered()` checks. A form whose layout has changed is refused. The blanks are not in the package, because the Department replaces them often: pass the current ones |
| `documents.ca_memorandum`, `documents.writeup` | write-ups as data. A sentence names a fact and the engine fills in the number, so a rewrite by a person or a model cannot invent one. What nobody has supplied shows as a yellow gap |
| `documents.excel` | exhibits with working formulas, each written only when it gives the engine's number |
| `classplan`, `exhibits.classplan` | class plans: the sequential analysis, frequency and severity bands from ZIP code data, factor weights with the order the regulations set and tempering or pumping, and the base rate offset |
| `data.class_experience` | `build_experience(policies, claims, claim_transactions, columns, as_of)`: the class plan table from raw records. Exposure and claims by rating category in effect on the day, with losses trended, capped at the minimum limits, developed and freed of deductibles and symbols; claims without cover and exposure that does not tie are findings |
| `exhibits.classplan_manual` | class plan Exhibits 9 and 10: from each relativity and base rate to the printed manual, and the state's sample risks priced step by step, with a check that the good driver discount comes last |
| `documents.ca_classplan` | `prepare_class_plan(plan, answers, experience=, current=, book=, examples=, blank=)`: Exhibits 4 to 10, the Explanatory Memorandum, Data Availability, the application (pages CP-1 to CP-10) and what is missing |
| `forms.ca_class_plan`, `forms.old_excel` | the class plan application, filled in inside the Department's own .xls file: cells and check boxes only, which `altered()` checks |
| `objections` | California's objection letters, from 34 public personal auto filings: a bank of the questions asked, how often, with real examples; the state's own comparisons of Exhibits 5, 7 and 8, on a run or a filled template, before the filing goes in; a ranked list of objections to expect, with the judgments that have no reason recorded; and a draft reply that restates each question, gives the run's numbers and recorded reasons, and marks every gap for a person | beyond |

### Rating plans and rating models

| Module | What it covers | Textbook |
| --- | --- | --- |
| `plan` | rating plan format v2: policies with vehicles, drivers, locations and other records inside; conditional steps, subtotals, a rounding rule on any step; exact, banded, wildcard and interpolated tables; driver assignment; results that read other coverages (umbrella, policy minimum); renewal caps that carry forward; new and renewal effective dates; save, load, fingerprint and self-checks. `from_v1` converts a `rating_plan` | ch. 2 |
| `plan.book`, `plan.balance` | whole books priced at once on a v2 plan, same answers as the single-policy rater; records that cannot be priced are listed with the step that failed; base rates solved for every coverage together, or for the whole policy, on the real rules and published rounding. | ch. 14 |
| `plan.builder`, `plan.templates` | building a rating plan from scratch, from a template (personal auto, homeowners) or from a filed plan: coverages, rating variables, factor tables by value, band, curve or pair, charges, minimums, rated driver; drafts can be saved unfinished, and every gap is listed in words before the plan can rate. A new structure can be taken through the filing run | ch. 2, 9 |
| `modeling` | GLM fitting: Poisson, Gamma and Tweedie (power estimated from the data), categories, bands, splines, hinges, interactions, factors held fixed, whole-term tests, variable selection, warnings for thin or overlapping data; holdout by policy or year, lift, double lift against current rates, actual vs expected by level, stability by year, review statistics. GLM import: R, SAS, statsmodels and plain coefficient or relativity tables (CSV or Excel), with a check that reproduces the carrier's own predictions and says where any difference sits. Either way: factor tables for a v2 plan. Needs `pip install -e ".[glm]"` | ch. 10 |

### Calculations, usable on their own

| Module | What it covers | Textbook |
| --- | --- | --- |
| `exposure` | written, earned, unearned, in-force premium and exposure | ch. 4-5 |
| `onlevel` | rate level indices, parallelogram method (any term, CY or PY) | ch. 5 |
| `trend` | exponential / linear fits, trend factors, trend periods, two-step premium and loss trend | ch. 5-6 |
| `trend_tests` | trend standard errors, p-values, intervals, Durbin-Watson, seasonality, one-time level shifts, outliers; trend on limited and excess losses; blended outside indices | beyond ch. 6 |
| `development` | triangles, link ratios, simple / volume-weighted / geometric / ex-hi-lo averages, CDFs, chain ladder, BF | ch. 6 |
| `reserving` | Cape Cod (standard and generalized), Benktander, fitted tails (exponential decay, inverse power, paid to incurred), Clark growth curves with process and parameter error, Berquist-Sherman case adequacy and settlement rate, Mack standard errors, bootstrap reserve distribution | beyond ch. 6 |
| `losses` | excess (large) loss factor, ULAE ratio, non-modeled cat provision | ch. 6 |
| `catastrophe` | excess wind load from 20+ years, modeled average annual loss by territory with demand surge and LAE, net cost of reinsurance from an event table | beyond ch. 6 |
| `expenses` | premium-based and exposure-based expense projection, permissible loss ratio | ch. 7 |
| `profit` | underwriting profit for a target return on surplus after investment income and tax, policyholder funds, the return a given provision earns | beyond ch. 7 |
| `credibility` | classical standard, square-root rule, Buhlmann, empirical Bühlmann-Straub (EPV/VHM estimated from several years), trended present rates complement | ch. 12 |
| `indication` | loss ratio method (full exhibit), pure premium method | ch. 8 |
| `california` | the 10 CCR §2644 prior approval formula (highest and lowest permitted premium), class plan factor weights and order (§2632.8), good driver discount | |
| `implementation` | average differential change, offbalance, proposed base rate, minimum premium offset | ch. 14 |
| `classification` | one-way pure premium and loss ratio (with and without credibility), adjusted pure premium, normalization, minimum bias (balance principle, multiplicative or additive; `method="average"` for severity, equal to a Gamma GLM), sequential analysis (incl. the CDI class plan Exhibit 4 step: actual / expected pure premium, square-root credibility, balanced current complement, off-balance), filing-style territory loss ratio indications | ch. 9-10, App. E |
| `capping` | change by level with off-balance, W&M capping (base and non-base levels), exact multi-segment caps and floors, premium transition rule, rate impact (dislocation) distribution, sample-policy re-rate | ch. 13-14 |
| `limits` | limited average severity, ILFs from uncensored and censored (layered) data and fitted curves, loss elimination ratios (ground-up and net), excess-layer complements, ITV rates, coinsurance | ch. 11-12 |
| `commercial` | premium discount, loss constant, ISO-style and NCCI split experience mods, schedule rating with category ranges, large deductible premium, retrospective premium | ch. 11, 15 |
| `bureau` | loss cost multiplier, rate from loss cost, company rate change from bureau change and deviation, competitor-based adjustments | ch. 14, App. D |
| `exhibit_checks` | arithmetic checks on a filing's own exhibits: column totals, dislocation table bands, averages and percent changes (the checks a regulator's objection letter makes) | |
| `audit` | `Selection` (judgment value + source + rationale), `Step` (audit trail line) | |
| `rounding` | half-up rounding that matches exhibits and Excel | |

### Textbook reference versions

Simple versions kept to reproduce printed examples line by line. New work should use
`plan`, `plan.balance` and `modeling`. The old import paths (`ferguson_ratemaking.glm`
and so on) still work.

| Module | What it covers | Textbook |
| --- | --- | --- |
| `textbook.rating_plan` | rating plan as data (base rates, factor tables, interpolated tables, discounts, schedule rating, additive charges, minimums, per-step rounding), rater, tie-out check (99% within $1, total within 0.1%) | ch. 2, 14 |
| `textbook.base_rate` | expense fee, base rate with and without differential changes, extension of exposures, approximated average differential, exact re-rate off-balance on the in-force book (honors minimums and rounding), average-factor fallback | ch. 14 |
| `textbook.glm` | GLM import: log-link coefficients to relativities, rebasing to a base level with intercept shift, base loss cost, +/- 2 SE bands, continuous variates, frequency x severity and peril combination, credibility blend, offsets, interaction tables, hinge functions, centering a log variate, Wald p-values. | ch. 10 |

## See it work

```
pip install -e .
python examples/appendix_a_auto.py
```

Prints the textbook's Appendix A auto indication, row by row, ending at -6.2%.
Selections are marked in the script; change one and rerun.

## Run the tests

```
pip install -e ".[dev]"            # add ,crosscheck for the GLM and spreadsheet cross-checks
pytest
```

The cross-checks skip without their extras or data. `ruff check` finds unused and
undefined names; both run on every pull request. `tests/golden/` rebuilds textbook tables from their printed inputs
and checks the printed outputs:

| Worked example (W&M 5th ed.) | Line | Result |
|---|---|---|
| Appendix A | Personal auto | Exact, indication -6.2% |
| Appendix B | Homeowners (pure premium) | Exact, indicated base rate $850.76 |
| Appendix C | Medical malpractice (BF, credibility) | Exact, credibility-weighted 41.6% |
| Appendix D | Workers comp (loss cost filing) | Exact, industry +10.8%, company +7.5% |
| Appendix E | Rating factor relativities | Within 0.1% (one class +1.2% vs printed +1.1%) |
| Mack (1993) RAA triangle | General liability reserving | Exact, total IBNR 52,135 |
| Mack (1993) and England & Verrall (1999), Taylor-Ashe triangle | Reserve error | Exact: standard error of every year and 2,447,095 in total; dispersion 52,601; bootstrap within simulation error of 2.95M |
| Clark (CAS Forum, Fall 2003) | Growth curve reserving, LDF and Cape Cod methods | Parameters to 6 digits, reserves within $25, error by year and covariance matrix exact. The paper prints one cell of the triangle as 2,182,708 where Mack has 2,218,270; its answers follow from the printed figure |
| Friedland, Estimating Unpaid Claims (CAS) ch. 9, 10, 13 | Benktander, Cape Cod, both Berquist-Sherman adjustments | Cape Cod exact ($570,800,677K); adjusted triangles exact to displayed rounding |
| Real filing: Assurant Choice Homeowners, CA (SERFF ASPX-132197145) | Homeowners, CA prior approval | Trend, development, cat, credibility exact; on-level within 0.0002; CA max/min permitted premium within 0.03% |
| Ch. 2 rating manuals | Homeowners, med mal, workers comp | Exact: $501, $282, $5,782 through the rater |
| Ch. 9 (Tables 9.9-9.14) | Territory relativities | Exact: pure premium, loss ratio, adjusted pure premium |
| Ch. 10 minimum bias | Gender x territory | Exact first iteration; converged answer equals a Poisson GLM fitted independently (statsmodels) |
| Ch. 11-12 | ILFs, deductibles, excess layers, ITV, coinsurance | Exact (LAS 77,046 / 121,621 / 136,834; LER 0.135, 0.107; complements 400,000 / 428,571 / 26,655) |
| Ch. 14 (Tables 14.2-14.13) | Base rate, off-balance, capping | Exact ($218.07, $217.96, $217.85; caps 0.8489 and 0.6716 / 1.0850). 7 of 36 printed rows in Table 14.4 are inconsistent with the table's own formula; the average and base rate are not affected |
| Ch. 11, 15 | Premium discount, loss constant, experience mods, large deductible | Exact (ISO +10.7%, NCCI 1.051, $308,824) |
| Real filing: Occidental Fire & Casualty, NY homeowners (SERFF OCCD-133806017) | Territory loss ratio relativities (Exhibit EXP-5) and sample policy changes | Loss ratios and credibility exact (standard pinned to 31,500 exposures); adjusted LRs within 0.2 pts; indicated relativities within 0.01 |
| Real filing: California Capital, CA farmowners (SERFF CIGI-132522316) | Rate distribution by territory (Ex. 14), customer dislocation (Ex. 20) | Bands, counts, premiums and +5.0% exact through `dislocation`; Ex. 14 ties; `exhibit_checks` flags the 7 Ex. 20 rows (and total row) whose average columns do not equal premium / count |
| CAS Monograph 5 (GLMs for Insurance Rating, 2025 rev.) | Factors from coefficients, rebasing, p-values, offsets, hinges, interactions, centering (Tables 4-12) | Matches every derived number; Table 5's 0.88 and Table 4's van p-value come from unrounded estimates (0.87 and 0.4914 from the printed ones) |
| Real filing: AIG Private Client Group personal auto, CA (SERFF APCG-131964444) | CDI Prior Approval Rate Template pages 7.1-7.7 (7 coverages), rate impact by component, base rates, base rate overstatement correction, dislocation | Every computed template line within 1e-9 (the template counts years as days / 365.25). Findings: Exhibit 14's +6.9% total is weighted by template premium, not the exhibit's own re-rated premium row (+7.5%); the memo's +29.8% indication is from an earlier template version (+30.3% in the one filed); Exhibit 18's two tables start from current premiums $24,585 apart. The template check also passes on AIG's 2025 filing (SERFF APCG-134432425, newest template edition 12-19-2024, regular and collector vehicles) |
| Real filing: AIG class plan, CA personal auto (SERFF APCG-131307583, CDI 18-150; companion of APCG-131307760) | Exhibit 4 sequential analysis for 6 coverages x 14-19 rating factors (exposure, losses, current and proposed relativities by level, credibility, off-balance, §2632.8 factor weights), Exhibit 7 CDI proxy weights and factor order, good driver discount | Every column reproduced within 1e-5 except the filer's own slips: current weights on 4 sheets use the proposed base rate; MP severity band 4 carries a stale distribution (3.78% vs 3.96% of exposure); 3 hand-overridden credibility-weighted cells. Exhibit 7 order holds (PD by 0.02-0.11). Exposure-weighted off-balance vs the rate filing's in-force re-rate (BI): mileage +4.68% vs +4.05%, marital +4.01% vs +5.14% |
| Real filing: California Casualty, CA personal auto (SERFF CALC-134242288) | Rating manual Tables 8-19 in plan format v2 with the filed driver assignment rule, priced against Exhibit 10's worked examples | All 22 checkable premiums to the dollar. The filing contradicts itself on Example 2 BI (prints $810, its factors give $952), five Example 3 band factors printed as 0, and single drivers given the married factor |
| Real filings: CSAA General (SERFF WSUN-134134042), its sister company CSAA Insurance Exchange (WSUN-134058272 and the filing before it, WSUN-133802823) and Safeway (PERR-133597619), CA personal auto rate filings, all approved | The whole indication through `FilingRun`, 31 coverages, from the CDI Standard Exhibits and Rate Templates | With the carrier's selections, the highest and lowest permitted changes agree within 0.1 point by coverage and 0.03 overall (Exchange 0.25 and 0.15); what is left is trend years counted in days. Development averages and all fitted trends exact. `test_serff_ca_native_runs.py` gives the run the same four filings as they are, with their own year ends, years and fees by coverage, no expense table, and California's credibility defaults, and the ranges still agree within 0.2 point (0.3 for the Exchange's 2023 filing) |
| Real filings: four CSAA California auto class plans, 2019-2021 (SERFF WSUN-131996504, -131996506, -132188015, -132386744) and the example in rate filing WSUN-134058272 | 33 rating worksheets (25 different) under two rating orders, base rate offsets, model year factors, and coefficients to factors for the vehicle symbol model | Exact, line by line to the filed whole-dollar premium. Factors are read off the worksheets, so finding them in the manual is not tested |
| Real filing: Safeway, CA personal auto (SERFF PERR-133597619) | Sample vehicle worksheet with three rounding rules and added factor groups | Exact at every step: $336, $64, $566 ($966 a year; format v1 gives $970) |
| ISO Commercial Lines Manual Rule 6 example (printed in a Swiss Re CA commercial auto filing) | Experience rating with MSL, detrend, EER, LDF | Exact: subject loss cost $260,229, includable $274,300, AER 1.160, +7.2% debit |

Textbook exhibits compute from *displayed* (rounded) intermediates, so the
tests pass `decimals=` where an exhibit rounds. With full precision the
answers move by a few cents or a tenth of a point.

`tests/test_unit_properties.py` checks invariants, for example that the
parallelogram method equals extension of exposures on a uniformly written book.

Independent checks of the factor math:

* `tests/test_factor_hypothesis.py` (Hypothesis) generates random rating plans
  and books and checks properties that must always hold: the exact re-rate
  off-balance identity, base rate solve round trip, rater monotonicity, GLM
  rebasing invariance, caps never exceeded, minimum bias balance, transition
  compounding, dislocation partitions the book, LAS/LER shapes. Set
  `HYPOTHESIS_EXAMPLES` for more cases (CI's crosscheck job runs 1,000). It
  found two real issues, now handled: W&M's one-pass capping can push an
  uncapped level over the cap (`CappedLevels.over_cap_after` flags it; use
  `capped_changes_exact`), and the base rate secant solve can stall on the
  rounding step function (it now falls back to bisection).
* `tests/intake/` rebuilds the synthetic carrier's premium, exposure and
  triangles from raw transactions and matches its own summaries to the cent;
  `scripts/check_messy_carrier.py` runs the standard checks on the messy copy
  and finds the defect behind each of the ten answer key entries it covers (the
  bordereau's territory codes and the stale manual page are not in that script).
* `tests/run/` takes a synthetic carrier from raw transactions to a proposed
  rating plan with no manual steps, redoes an indication by hand, compares the
  developed ultimates with the true ones, and replays a saved run.
* `tests/modeling/` checks our fits against statsmodels (coefficients, standard
  errors, deviance) for all three families, and `scripts/fit_synthetic_carrier.py`
  fits the synthetic carrier's 52,350 claims with current rates held fixed: all
  four planted gaps fall inside the 95% intervals (1.12, 1.15, 1.08, 0.93 true;
  1.160, 1.147, 1.079, 0.933 found).
* `tests/test_glm_crosscheck.py` fits a 30,000-policy Poisson book with
  statsmodels and glum: the two agree, `glm` import + rebasing reproduces
  their predictions to 1e-10, and `minimum_bias` equals the GLM to 1e-7.
* `tests/test_spreadsheet_crosscheck.py` builds `docs/factor_crosscheck.xlsx`
  (`scripts/build_crosscheck_workbook.py`) with plain Excel formulas, has
  LibreOffice recalculate it, and compares every value to the engine.
* `scripts/crosscheck_fremtpl.py` / `tests/test_fremtpl_crosscheck.py` run the
  factor math on real data: the French motor TPL book (freMTPL2, 678,013
  policies, OpenML datasets 41214 and 41215; not in the repo, set
  `FREMTPL_FREQ` and `FREMTPL_SEV` to local copies). On six rating variables,
  statsmodels and glum agree; minimum bias equals the Poisson frequency GLM
  and the Gamma severity GLM to 1e-13; GLM import and rebasing reproduce every
  policy's prediction and the standard errors; a rating plan with relativities
  rounded to 3 decimals ties out on 99.9% of policies within $1 (total within
  0.02%); the base rate solve hits the modelled total.
* `scripts/crosscheck_books.py` / `tests/test_casdatasets_crosscheck.py` repeat
  this on four more public books from CASdatasets (Belgian MTPL 1997,
  Australian private motor 2004-05, French pricing game 2015, Swedish
  motorcycle), fetched at run time. A third fitter, R's `glm()`, joins
  statsmodels and glum where R is installed. All agree; minimum bias equals
  both GLMs; import reproduces every policy. A 3-decimal manual ties out on
  three books but not on the Swedish motorcycle book (steep relativities,
  premiums up to ~$20,000): 98% within $1. With 4 decimals it passes.
* `tests/test_actuar_crosscheck.py` compares limits, deductibles and
  credibility with the R package actuar (reference values in
  `tests/data/actuar_reference.json`, from `scripts/actuar_reference.R`):
  LAS, ILFs and LERs for lognormal, Pareto and Weibull curves (1e-6),
  empirical LAS/LER on actuar's dental data and Bühlmann-Straub credibility
  on Hachemeister's data (1e-12).
* `tests/test_synthetic_known_answers.py` builds books from chosen
  relativities and checks the engine gets them back, including the messy
  cases: correlated variables (the one-way overstates a territory by 20%+,
  minimum bias does not), GLM intervals covering the truth, a thin class
  (square-root credibility cuts the squared error by 75%+ over 200
  replications), a level with no claims (flagged), bad records (refused),
  and a mis-keyed manual factor (the tie-out fails and points at it).

`scripts/crosscheck_public_triangles.py` (optional, needs `chainladder`)
compares the chain ladder against the independent `chainladder` package on
758 CAS Schedule P triangles (exact agreement) and backtests one year of
development: predicting the hidden 1997 diagonal from 1988-1996 data lands
within 5% for about 95% of private passenger auto companies and about half
of other liability companies.

## Synthetic carrier generator (`ferguson_ratemaking.synth`)

A fictional carrier built from one hidden "truth", rendered into the files a
carrier would send us, with planted defects and an answer key. The plan is
section 4.5 of the data model doc ("The generator step by step"). First line:
California personal auto. Everything it produces is labelled synthetic.

| Step | Status | Code |
|---|---|---|
| 1. Configure a carrier | built | `synth/config.py`, `synth/templates/ca_personal_auto.json`, `synth/carriers/ca_auto_example.json` |
| 2. Draw the book | built | `synth/book.py` |
| 3. Rating manual and history | built | `synth/manual.py` |
| 4. Policy lifecycle | built | `synth/lifecycle.py` |
| 5. True risk and claims | built | `synth/risk.py` |
| 6. Claim development | built | `synth/develop.py` |
| 7. Expenses and investment income | built | `synth/finance.py` |
| 8. Render the seven packages | built | `synth/render.py` |
| 9. Messy copies and planted defects | built | `synth/messy.py` |
| 10. Answer key | not yet | |

```bash
pip install -e ".[dev,synth]"
python -m ferguson_ratemaking.synth.book ca_auto_example out/     # 20,000 policies in ~3 s
python -m ferguson_ratemaking.synth.manual ca_auto_example out/   # manual versions + rate changes
python -m ferguson_ratemaking.synth.lifecycle ca_auto_example out/  # every premium transaction, ~3 min
python -m ferguson_ratemaking.synth.risk ca_auto_example out/       # steps 2-5: every claim at ultimate, ~4 min
python -m ferguson_ratemaking.synth.develop ca_auto_example out/    # steps 2-6: claim histories + triangles, ~5 min
python -m ferguson_ratemaking.synth.finance ca_auto_example out/    # steps 2-7: + expenses and yields, ~5 min
python -m ferguson_ratemaking.synth.render ca_auto_example packages/ # steps 2-8: the seven packages, ~6 min
python -m ferguson_ratemaking.synth.messy packages/ out/ messy/      # step 9: messy copy + defect log, ~1 min
```

writes `book_policies.csv`, `book_drivers.csv`, `book_vehicles.csv` (one
row per rated vehicle with its rated driver's fields), `book_calibration.json`
(mix check, IPU convergence, facts) and `carrier.json`.

* **Line template** (`scripts/build_ca_auto_template.py` rebuilds it): target
  mix for most rating variables from AIG's CA class plan Exhibit 4 (SERFF
  APCG-131307583, exposure by level), copula loadings and the vehicle age mix
  from freMTPL2, coverage take-up from AIG exposure by coverage. Values marked
  `assumed` (limits, deductibles, some loadings) are ours to review.
* **Book**: Gaussian copula over household, location, driver experience and
  vehicle age scores; iterative proportional updating (Ye et al. 2009)
  reweights whole households so every checked variable's per-vehicle mix
  matches the exhibit; households are then selected without replacement.
  The check passes (total variation distance under 0.01 + twice the sampling
  noise) for 500 to 500,000 policies.
* **Household and BI limit mix** come from California Casualty's 2025 class
  plan (SERFF CALC-134242288, mass market, labelled drivers x vehicles), so
  13% of vehicles have no driver of their own (California Casualty 14%; AIG's
  high-net-worth book 22%). AIG's household factors are keyed vehicles_drivers
  (they fall like a multi-car discount). Good driver share 94% vs AIG's 91%.
* **Manual** (step 3): AIG's rating order (manual Ed. 07-18, Rule 7), limit
  and deductible factors (Rule 8) and Exhibit 4 relativities, nudged so the
  carrier is not a copy; whole-dollar base rates solved to average premium
  targets (placeholders until NAIC figures arrive). History is built backwards
  from today; each change's size is measured by re-rating the book. A fast
  rater prices the whole book and ties out to the engine's `RatingPlan` to the
  cent.
* **Lifecycle** (step 4): month by month over the history; renewals (annual
  retention, per-term for 6-month policies, lower after big price rises),
  licence years, vehicle age and persistency advance at renewal; add/remove
  vehicle, move, deductible change, cancellations (insured, non-payment) and
  reinstatements at assumed monthly rates; new business to the growth target
  with a spring peak. Each row carries its characteristics, annual premium
  after the transaction and written premium; re-rating any row on its manual
  version gives the booked amount to the cent. `summarise` gives written and
  earned premium and exposures by year or quarter.
* **True risk and claims** (step 5): the lifecycle is cut into pieces of
  cover (per vehicle, transaction and accident year; they add back to step
  4's earned car-years). True relativities are the current manual's with
  planted gaps (young drivers, low mileage, best/worst territory bands), the
  answer key's "truth". Frequency and severity follow California's ISO Fast
  Track path 2017-2023 (CSAA WSUN-134134042; BI and PD to 2025 Q1 from Wawanesa
  WAWA-134754803; extracted by
  `scripts/extract_iso_fast_track.py`), extended with CPI. Paid severity at
  mid-2025 hits Fast Track; base frequency is solved so the latest year's
  loss and DCC ratio at current rates hits the template target. Poisson
  counts with a gamma household effect, lognormal sizes, deductibles (claims
  under them are never reported) and limits, DCC, and four comprehensive
  catastrophe days. Outputs `claims_ultimate.csv`,
  `true_expected_by_accident_year.csv` (expected vs simulated, with on-level
  premium), `true_trend_index.csv`, `true_risk.json`, `claims_checks.json`
  (book frequency/severity vs Fast Track 2023, liability loss ratios vs
  Schedule P peers).
* **Claim development** (step 6, SynthETIC-style): report delay (with a late
  tail), settlement time growing with claim size, partial payments, case
  reserves that start low on injury coverages and firm up, claims closed
  without payment. Paid always ends at the step 5 ultimate. Outputs
  `claims_register.csv`, `claim_events.csv.gz` and `triangles_annual.csv`
  (paid/case/incurred loss and DCC, reported and closed counts by coverage,
  cat flag, accident year and age at the valuation date). Example liability
  link ratios: paid 2.01 / 1.22 / 1.10 / 1.05, incurred 1.14 / 1.03 / 1.01,
  inside Schedule P peers' p10-p90 (medians 1.74 / 1.21 / 1.09 / 1.04 and
  1.14 / 1.03 / 1.01); BI paid 3.5 / 1.47 / 1.19 vs CSAA's California 4.7 /
  1.49 / 1.12.
* **Expenses and investment income** (step 7): commissions (plus contingent
  commission in good years), other acquisition, general, premium tax (2.35%),
  licences and fees, ULAE, CCR 2644.10 excluded expenses and installment fee
  income, by calendar year and coverage. Fixed amounts are in 2025 dollars
  scaled by CPI. Portfolio yield follows Treasury rates with a lag. CDI
  parameters (efficiency standard, leverage factors, reserves ratios,
  risk-free rate) copied from CSAA's 2024 prior approval template. Example
  expense ratio about 31% (efficiency standard for an independent-agency
  writer 35%).
* **Packages** (step 8): P1 full detail (policy transactions, claims, claim
  transactions to the valuation date, in-force listing, current manual), P2
  data mart workbook (premium/exposure by year and quarter, paid/incurred and
  count triangles per coverage, rate history, by-level summaries with on-level
  premium), P3 aggregates, P4 policy bordereau and loss runs at each
  year-end, P5 reserving ultimates (incurred chain ladder) and premium, P6
  prior filing exhibits valued a year earlier (PDF and Excel) plus the new
  year, P7 bureau-style loss costs by territory band with the carrier's
  expenses and experience, and the manual as Excel and PDF.
  `render_checks.json` reconciles every package against P1 (all ties within
  rounding; P5 chain-ladder ultimates within about 1.5% of the true ultimates on the example).
* **Messy copies** (step 9): a second copy of the packages in each carrier's
  own house style (system column names such as `CLM_NBR` and `PD_LOSS_AMT` in
  P1, TPA loss-run headings in P4, `Prem Earned` in P2, wide triangles one tab
  per coverage with merged titles and $000s in P3, `LDF` meaning
  age-to-ultimate in P5; dates as `20250131` or `01/31/2025`; coded values such
  as `OTC` and `CN`) with one planted defect of each type in the data model
  doc's catalogue: duplicate claims (some renumbered), a catastrophe left
  uncoded, cancellations booked with positive return premium, old closed claims
  purged from later loss runs, net premium under a "direct" heading,
  territory codes renumbered mid-history, and one stale manual page. The
  `_answer_key` folder logs every defect (`defect_log.csv`, keys in
  `defect_rows.csv`, effect on totals), every label (`column_map.csv`) and
  every recoded value (`code_map.csv`). The clean copy is never changed.
* **Calibration data** (`scripts/fetch_calibration_data.py`): CPI medical,
  auto repair, used cars and all items (BLS via FRED, monthly from 1985), and
  Treasury yields (FRED), Schedule P private passenger auto link ratio and loss ratio percentiles by
  company size (181 companies, AY 1988-2007).

## Rules this codebase follows

1. **Pure calculations.** No I/O, no clock, no randomness, no global state. Only saving
   and loading runs and plans (`run.store`, `plan.library`) and `synth` touch files.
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

## Where Werner & Modlin is not enough

W&M is the right base for the formulas above, but it is an exam text with
toy examples. What a carrier's filing needs beyond it:

- **GLMs.** W&M explains why to use them but has no numeric example, and
  says offsets, weights, distribution choice (Tweedie), aliasing and
  rebasing are out of scope. Source: CAS Monograph 5, *Generalized Linear
  Models for Insurance Rating* (Goldburd, Khare, Tevet, Guller), and the
  *Practitioner's Guide to GLMs* (Anderson et al.). `textbook.glm` and `modeling` follow them.
- **Minimum bias variants.** Only the multiplicative balance principle is
  worked. Feldblum & Brosius (2002) covers the rest.
- **Territory ratemaking.** Ch. 11 is descriptive (spatial smoothing,
  clustering); no method is specified, so nothing is codified yet.
- **ILF details.** Risk loads, compound and split limits, and ISO's mixed
  exponential method (Palmer 2006) are out of W&M's scope.
- **Real rating algorithms.** Per-coverage base rates, household and
  multi-car composites, driver-to-vehicle assignment, vehicle symbols and
  manual rounding rules come from carrier manuals and filings, not the text.
  The rater handles the structures; each carrier's plan is data.
- **Policy-level capping and dislocation.** W&M caps one variable at a time
  and shows a transition rule; it does not show the off-balance of a
  per-policy transition or how filings display rate impact. Those follow
  filing practice (Occidental, Auto Club KY seed filings).
- **Regulation.** State rating rules (for example California's sequential
  analysis for auto), prohibited variables, the NAIC predictive model white
  paper review checklist, capping and notice rules. W&M points to them but
  does not contain them.
- **Bureau programs.** ISO and NCCI loss cost multiplier forms, expense
  constants and the actual experience rating plan tables (split point,
  ballast, weights) come from the bureau manuals.

## Adding a calculation

1. Write the formula, inputs (data vs selection), output and textbook page in the docstring.
2. Add a golden test in `tests/golden/` with the textbook's printed inputs and outputs.
3. Only then implement. Match to the displayed precision; document any rounding convention.
