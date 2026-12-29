# Guide for new engineers

## The path of a filing

```
carrier files -> data -> run -> exhibits -> documents
                          ^
              plan, modeling, and the calculation modules
```

1. **`data`** turns a carrier's file into a standard table with a saved column mapping, and lists every problem it finds.
2. **`run`** holds one filing. `run.filing.FilingRun` takes settings, tables and choices, and works out each step when asked.
3. **`plan`** holds rating plans as data and prices books of policies. **`modeling`** fits or imports GLMs.
4. **`exhibits`** turns a run into filing exhibits and rate pages, and checks that they all show the same numbers.
5. **`documents`** writes a California filing: the state's forms (through **`forms`**), the memorandum, the Excel exhibits and the list of what is missing.

The other modules, such as `trend`, `credibility` and `capping`, are plain calculations. They do not know about runs or files.

## A first run

```python
from datetime import date
from ferguson_ratemaking.run.filing import FilingRun, Settings
from ferguson_ratemaking.exhibits.filing import package

settings = Settings(coverages=("PD",), valuation=date(2025, 12, 31), effective=date(2026, 7, 1))
run = FilingRun(settings, tables)             # tables: name -> pandas DataFrame, see data/schema.py
run["indication/PD"].indicated_change         # any step, by name
run = run.choose("loss trend/PD", 0.05, "actuary", "recent quarters")   # gives a new run
run.concerns                                  # where the data does not settle a judgment, and why
run.trend_options("PD")                       # every trend on offer, and the change each would give
run.growth_options("PD")                      # each loss trend the state allows with its premium trend, and the change it gives
run["growth/PD"].reasons                      # why the engine recommends one of them
run = run.choose_growth("PD", "reported frequency and severity, 16 points", "actuary", "why")   # chooses both trends at once
coverage_view(run, "PD")                      # all of that for one coverage, as plain data (run/coverage.py)
run = run.add_context("Repairs moved to a cheaper network in March", "PD", "VP Claims", leaning="lower")   # what the data does not show yet
run.review()                                  # every judgment, and who approved it
package(run)                                  # the draft exhibits
```

`tests/run/test_filing_run.py` takes a whole synthetic carrier through this.

## Ideas to know

- **Steps.** A step has a name such as `indication/PD` and lists what it reads. `run/steps.py` lists them all. A step sees only what it names, so a change redoes only what depends on it.
- **Choices.** Every judgment is a named choice with a value, a source and a reason. Nothing is judged silently: a default is marked as not reviewed.
- **Growth waits for a person.** A run always gives a draft number. For California personal auto, `run.growth_band` shows where growth and the change it calls for ended up eight times in ten after a recommendation like this one. Where that could move the overall change by 2 points or more, usually four or five coverages, `approve` and the final package wait until someone chooses a trend with a reason. The band is measured from the recommendation and does not move with the choice.
- **Elsewhere, weak trends wait.** For other methods and lines (`Settings.line`) no past misses were measured. When the claims leave the yearly trend open by more than 3 points either way, or the last three years or the industry's trend sit more than 5 points from the engine's, `approve` and the final package refuse the engine's own trend until someone chooses one with a reason. This applies only where the other readings would move the overall change by 2 points or more; `run.small_concerns` lists the rest.
- **The filed change waits too, in California.** The state's formula gives a lowest and a highest change, and which one to file is the company's decision. A draft shows the highest and says it is not decided; `run.undecided` lists the coverages. `approve` and the final package wait until someone chooses with a reason: `run.choose("filed change/PD", 0.069, "Dana", "why")`, or `Pick("highest permitted")`. Other methods start from the credibility weighted change.
- **Years of data.** California's rule (10 CCR 2642.6) sets them for each coverage from its claims: the latest years until the data is fully credible, at most three, and more only while three years are less than 25% credible. Other methods use five. `Settings(years=...)` overrides both, and `run.years_for(coverage)` tells what is in use.
- **California's published figures come with the engine.** Give what only the company knows and the figures for each coverage are worked out: `Settings(..., method="california", california=Company(prior_effective, answers))` with `run.department.Company`. The answers are the same ones that fill in the Department's rate template. The yields change every month: `published().with_yields("bondYields.xlsx")` takes the Department's newest file, and `run.concerns` says when they are out of date.
- **Two trends.** Losses and premium both grow, and only the difference moves a rate. The premium trend is fitted from the premium table; send it by quarter. In California the two must use the same number of points, so choosing the loss trend moves the premium trend unless someone sets it.
- **Years.** A year is named for the calendar year it ends in, and may start in any month. The loss triangles set the month.
- **Runs never change.** `choose`, `with_settings` and `with_tables` give a new run that shares finished work with the old one.
- **Errors stop the run.** Data errors must be fixed or accepted with a reason. A repeated claim number can only be fixed; `run.without_repeated_claims` takes out exact copies.
- **Two sources are compared.** Give a carrier's reports beside its detail, as `loss_report@reserving study` or `premium_report@finance`. A gap over 2% is an error, with its likely cause. Without a loss total from the financial statements the approval list says so, because losses net of reinsurance or partly missing may not show in the claim file itself.
- **Tidy data can still be wrong.** `data/plausibility.py` asks when no catastrophe is marked, when every coverage's average claim drops by one share at once (reinsurance), when no claim closed without payment, and when two coverages look swapped. These are questions for the carrier and never stop the run.
- **The manual is proved.** Give `charged_premium`, what each policy in force pays. New base rates wait until the manual gives those premiums, or someone accepts the gap with a reason. Without the table the approval list says the manual was not checked.
- **Who and why.** `run.decisions()` is the record for a file or an examiner; `run.history(item)` has every step that led there. A choice approved with no reason stops the final package.

## Where to change things

| To | Go to |
| --- | --- |
| add a carrier's file layout | a `ColumnMapping`, which is data, not code |
| add a data check | `data/checks.py`, or `data/plausibility.py` for data that is valid row by row and looks wrong as a whole |
| add a catastrophe the checks should know | `EVENTS` in `run/industry.py` |
| take the Department's new factors | `forms.ca_rate_template.published(blank).with_yields("bondYields.xlsx").to_dict()`, saved as `run/data/ca_department.json` |
| change how a step is calculated | `run/steps_experience.py` or `run/steps_indication.py` |
| add a step or change what it reads | `run/steps.py` |
| add a setting or a judgment | `run/settings.py` |
| change how growth is fitted or recommended, or add a state's trend rule | `run/growth.py` |
| refresh the band of past misses, or add filings to it | `run/data/past_misses.json` and `run/misses.py` |
| add industry quarters | `run/data/industry_ca_personal_auto.csv` |
| add an exhibit | `exhibits/filing.py` |
| add a question the state asks, or its wording | `objections/question_bank.json` |
| add a comparison the state makes | `objections/state_checks.py` |
| add numbers a draft reply can use | `objections/evidence.py` |
| add a California numbered exhibit | `exhibits/california.py` |
| change what goes in a state form, or take a new edition of one | the form's file in `forms/`: its questions, cells and the labels it expects |
| change the memorandum or a class plan write-up | `documents/ca_memorandum.py`, `documents/ca_classplan.py` |
| change the class plan analysis, bands or weights | `classplan.py` |
| change how raw policies and claims become the class plan table | `data/class_experience.py` |
| change class plan Exhibits 9 and 10 | `exhibits/classplan_manual.py` |
| follow a new edition of the class plan application | `forms/ca_class_plan.py` (cells and boxes), `forms/old_excel.py` (the .xls file itself) |
| add a state rule or document list | `exhibits/state_requirements.json`, `exhibits/package_lists.json` |

`textbook` holds simple versions kept for printed examples. Do not build on them.

## Before a pull request

```
pip install -e ".[dev,synth]"
ruff check
pytest -q            # about 4 minutes; add -n4 with pytest-xdist to run in parallel
```

A new calculation needs a test against a printed example or a public filing. If a change moves an existing number, say so in the pull request.
