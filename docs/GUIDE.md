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
run.review()                                  # every judgment, and who approved it
package(run)                                  # the draft exhibits
```

`tests/run/test_filing_run.py` takes a whole synthetic carrier through this.

## Ideas to know

- **Steps.** A step has a name such as `indication/PD` and lists what it reads. `run/steps.py` lists them all. A step sees only what it names, so a change redoes only what depends on it.
- **Choices.** Every judgment is a named choice with a value, a source and a reason. Nothing is judged silently: a default is marked as not reviewed.
- **Weak trends wait for a person.** A run always gives a draft number. When the claims leave the yearly trend open by more than 3 points either way, or the last three years or the industry's trend sit more than 5 points from the engine's, `approve` and the final package refuse the engine's own trend until someone chooses one with a reason. This applies only where the other readings would move the overall change by 2 points or more; `run.small_concerns` lists the rest.
- **Two trends.** Losses and premium both grow, and only the difference moves a rate. The premium trend is fitted from the premium table; send it by quarter. In California the two must use the same number of points, so choosing the loss trend moves the premium trend unless someone sets it.
- **Years.** A year is named for the calendar year it ends in, and may start in any month. The loss triangles set the month.
- **Runs never change.** `choose`, `with_settings` and `with_tables` give a new run that shares finished work with the old one.
- **Errors stop the run.** Data errors must be fixed or accepted with a reason.

## Where to change things

| To | Go to |
| --- | --- |
| add a carrier's file layout | a `ColumnMapping`, which is data, not code |
| add a data check | `data/checks.py` |
| change how a step is calculated | `run/steps_experience.py` or `run/steps_indication.py` |
| add a step or change what it reads | `run/steps.py` |
| add a setting or a judgment | `run/settings.py` |
| change how growth is fitted or recommended, or add a state's trend rule | `run/growth.py` |
| add an exhibit | `exhibits/filing.py` |
| add a California numbered exhibit | `exhibits/california.py` |
| change what goes in a state form, or take a new edition of one | the form's file in `forms/`: its questions, cells and the labels it expects |
| change the memorandum or a class plan write-up | `documents/ca_memorandum.py`, `documents/ca_classplan.py` |
| change the class plan analysis, bands or weights | `classplan.py` |
| add a state rule or document list | `exhibits/state_requirements.json`, `exhibits/package_lists.json` |

`textbook` holds simple versions kept for printed examples. Do not build on them.

## Before a pull request

```
pip install -e ".[dev,synth]"
ruff check
pytest -q            # about 4 minutes; add -n4 with pytest-xdist to run in parallel
```

A new calculation needs a test against a printed example or a public filing. If a change moves an existing number, say so in the pull request.
