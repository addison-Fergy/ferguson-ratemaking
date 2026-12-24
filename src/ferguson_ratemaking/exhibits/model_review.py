"""The NAIC checklist for predictive models, answered as far as the numbers go.

Items and importance levels come from Appendix B of the NAIC white paper
"Regulatory Review of Predictive Models" (adopted by the Property and Casualty
Insurance Committee December 8, 2020), written for generalized linear models. The
wording here is ours and short; read the paper for the full request. Level 1
is needed for every review, level 4 only when questions remain. Section C.9
is about the regulator's own procedures and is left out.

Each item ends in one of three states:

``numbers ready``   the engine has the evidence, listed under ``evidence``
``needs a person``  it asks for words, sources or judgment
``answered``        a person has given the answer
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping

from .sheet import Column, Exhibit, exhibit

SOURCE = "NAIC, Regulatory Review of Predictive Models, Appendix B (2020)"

# id, level of importance (1 is highest), what is asked
_ITEMS = """
A.1.a 1 Where the data came from
A.1.b 4 Insurance data reconciled to outside reports
A.1.c 2 Geographic scope of the raw data and whether it fits the state
A.2.a 1 Overlap between variables in the model and its sub-models
A.2.b 1 Whether each sub-model was approved before
A.2.c 1 Sub-model output used as input, with vendor and version
A.2.d 1 Catastrophe model vendor, version and settings
A.2.e 1 How modeled catastrophe losses avoid double counting
A.2.f 1 Variables and sources behind any score
A.3.a 2 Adjustments to premium, exposure, loss and expense data
A.3.b 1 Adjustments to the aggregated data, such as bands
A.3.c 4 Data before and after adjustment
A.3.d 1 How missing data was handled
A.3.e 1 How duplicate records were handled
A.3.f 3 Outliers found and how they were adjusted
A.4.a 2 How the data was compiled and filtered
A.4.b 2 How the data was reviewed for accuracy
A.4.c 1 Material findings and limits in the data
B.1.a 1 Type of model and its role in rating
B.1.b 3 Modeling software and version
B.1.c 1 How data was split to train, test and validate
B.1.d 1 How the model was developed, start to finish
B.1.e 1 Pure premium, loss ratio or frequency and severity
B.1.f 1 Target variable
B.1.g 1 How variables were selected
B.1.h 3 How finely each variable is split
B.1.i 1 Whether the data was segmented
B.1.j 2 Credibility adjustments
B.2.a 3 Judgment used along the way
B.2.b 2 Adjustments after the fit, and reruns
B.2.c 3 How interactions were tested
B.2.d 1 Link function and distribution
B.2.e 2 Formula from data to output
B.2.f 3 Weights used
B.3.a 1 Data dictionary
B.3.b 4 Variables tried and dropped
B.3.c 3 Correlation between predictors
B.3.d 3 Why each variable should relate to loss
B.3.e 2 Any dimension reduction
B.4.a 1 Goodness of fit and validation
B.4.b 1 Every parameter with its significance
B.4.c 1 Significance threshold, and why any variable outside it stays
B.4.d 2 Whole-variable tests for discrete variables
B.4.e 2 Fit to the training data, by variable
B.4.f 2 Fit of continuous variables
B.4.g 2 Stability over time
B.4.h 2 How overfitting was addressed
B.4.i 3 Whether the model's assumptions hold
B.4.j 4 Five to ten sample records with output
B.5.a 2 Why the model improves on the current plan
B.5.b 3 Comparison of Gini coefficients
B.5.c 3 Double lift charts
B.5.d 2 Variables dropped and added since the old model
B.6.a 4 Contacts who built the model
C.1.a 1 Role of each model in the rating system
C.1.b 1 How the model changed the rating algorithm
C.1.c 1 Every rating variable, in plain words
C.2.a 2 How each rating variable relates to risk
C.3.a 1 Indicated factors beside current and selected
C.3.b 1 Support for each selection
C.3.c 2 Overlap between model inputs and separate factors
C.4.a 2 Credibility of the output
C.4.b 2 Why the plan is less detailed than the model
C.4.c 2 Why the plan is more detailed than the model
C.5.a 2 Adjustments to model output, such as bands
C.6.a 4 State experience by variable and year
C.6.b 4 Differences between the model and state experience
C.7.a 4 Five variables that swing premiums most
C.7.b 3 Tests of small changes in one characteristic
C.7.c 2 Impact on renewals and what is done to soften it
C.7.d 2 Rate dislocation, from re-rating the book
C.7.e 3 Exposure distributions and rate change by level
C.7.f 3 Characteristics that stay fixed over a policy's life
C.7.g 3 A way to calculate a consumer's rate
C.7.h 1 Outside data, and how consumers can correct it
C.8.a 1 Manual rates match the model and its adjustments
"""


@dataclass(frozen=True)
class Item:
    id: str
    level: int
    asks: str
    status: str = "needs a person"
    evidence: str = ""  # where the numbers are, or what they say
    answer: str = ""


def checklist() -> tuple[Item, ...]:
    out = []
    for line in _ITEMS.strip().splitlines():
        id, level, asks = line.split(" ", 2)
        out.append(Item(id, int(level), asks))
    return tuple(out)


def review(
    statistics: Mapping[str, Any],
    *,
    answers: Mapping[str, str] | None = None,
    stability: Any = None,
    factor_support: bool = False,
    impact: bool = False,
    samples: bool = False,
    pages_checked: bool = False,
) -> tuple[Item, ...]:
    """Fill in the checklist from ``modeling.validate.review_statistics`` and the filing's exhibits.

    The flags say which exhibits exist. ``answers`` gives a person's words by
    item id. An item with both keeps its evidence beside the answer.
    """
    form, fit = statistics["form"], statistics.get("fit", {})
    held = statistics.get("validation")
    terms = ", ".join(form["terms"])
    ready: dict[str, str] = {
        "B.1.a": f"GLM predicting {form['predicts']}", "B.1.e": f"{form['predicts']} is modeled", "B.1.f": f"target: {form['predicts']}",
        "B.2.d": f"{form['link']} link, {form['family']}" + (f", variance power {form['variance_power']:g}" if form.get("variance_power") is not None else ""),
        "B.2.e": "exp(sum of coefficients)" + (f", with fixed factors for {', '.join(form['fixed_factors'])}" if form["fixed_factors"] else ""),
        "B.4.b": f"{len(statistics['coefficients'])} coefficients with standard errors and p-values", "C.1.c": f"in the model: {terms}",
        "B.4.c": f"{len(statistics['not_significant'])} coefficients above 0.05" + (": " + ", ".join(statistics["not_significant"][:5]) if statistics["not_significant"] else ""),
    }
    if statistics.get("term_tests"):
        ready["B.4.d"] = f"whole-term tests for {len(statistics['term_tests'])} variables"
    if fit:
        ready["B.4.e"] = "fit measures on the training data: " + ", ".join(sorted(map(str, fit)))
    if held:
        ready["B.1.c"] = f"{held['train_rows']:,} rows to fit, {held['test_rows']:,} held out"
        ready["B.4.a"] = f"held-out actual to expected {held['actual_over_expected']:.3f}, lift in {len(held['lift'])} groups"
        ready["B.4.h"] = f"Gini {held['gini']['model_on_training_data']:.3f} on training data, {held['gini']['model']:.3f} held out"
        if held["gini"]["current_rates"] is not None:
            ready["B.5.b"] = f"Gini {held['gini']['model']:.3f} against {held['gini']['current_rates']:.3f} for current rates"
        if held.get("double_lift"):
            ready["B.5.c"] = f"average error {held['double_lift']['model_error']:.1%} against {held['double_lift']['current_error']:.1%} for current rates"
    if stability is not None:
        ready["B.4.g"] = "factors refitted by period"
    if factor_support:
        ready["C.3.a"] = "factor support exhibits"
    if impact:
        ready |= {"C.7.a": "rate impact drivers exhibit", "C.7.d": "rate impact exhibits"}
    if samples:
        ready["C.7.g"] = "sample risks with every step"
    if pages_checked:
        ready["C.8.a"] = "rate pages rebuilt into a plan and re-rated"
    answers = answers or {}
    items = checklist()
    unknown = set(answers) - {i.id for i in items}
    if unknown:
        raise KeyError(f"no checklist item {sorted(unknown)}")
    return tuple(replace(i, evidence=ready.get(i.id, ""), answer=answers.get(i.id, ""),
                         status="answered" if answers.get(i.id) else "numbers ready" if i.id in ready else i.status) for i in items)


def checklist_exhibit(items: tuple[Item, ...]) -> Exhibit:
    return exhibit("Model checklist", "Predictive model checklist", [
        Column("id", "Item", "text"), Column("level", "Level", "number"), Column("asks", "Asks for", "text"), Column("status", "Status", "text"),
        Column("evidence", "Evidence", "text"), Column("answer", "Answer", "text")],
        [{"id": i.id, "level": i.level, "asks": i.asks, "status": i.status, "evidence": i.evidence, "answer": i.answer} for i in items],
        footnotes=[f"Source: {SOURCE}. Level 1 is needed in every review, level 4 only when questions remain."])
