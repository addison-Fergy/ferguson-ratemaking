"""Starting points for a new rating plan: the usual structure, with the numbers left blank.

A template says what is rated, on what, and in what order. It holds no rates:
every base rate and factor is for the carrier (or a model) to fill in, and
``Draft.problems`` lists them until they are. Values such as territories, which
only the carrier knows, are empty lists.
"""
from __future__ import annotations

from typing import Callable

from .builder import Draft

YES_NO = ("Y", "N")


def blank(name: str = "New plan", state: str = "", line: str = "") -> Draft:
    return Draft(name, state, line)


def personal_auto(name: str = "Personal auto", state: str = "", line: str = "personal auto") -> Draft:
    """Vehicles, each rated on the driver with the highest experience factor."""
    d = Draft(name, state, line, carried="has_{coverage}").with_unit("vehicle", "vehicles")
    liability, damage = ("BI", "PD", "MP", "UM"), ("Comp", "Coll")
    for c in liability + damage:
        d = d.with_coverage(c)
    d = d.with_rated_person("driver", "drivers", link="rated_driver", by="years_licensed")
    d = (d.with_variable("driving_record", ["clean", "1 point", "2 points", "3 or more points"], on="driver")
         .with_variable("annual_mileage", low=0, high=100_000)
         .with_variable("years_licensed", low=0, high=80, whole=True, on="driver")
         .with_variable("territory", [])
         .with_variable("symbol", [])
         .with_variable("limit", [], on="policy")
         .with_variable("deductible", [])
         .with_variable("multi_vehicle", YES_NO, on="policy"))
    return (d.with_factor("driving_record", by_coverage=True)
            .with_factor("annual_mileage", ["0-5,000", "5,000-10,000", "10,000-15,000", "15,000+"], by_coverage=True)
            .with_factor("years_licensed", ["0-2", "3-5", "6-9", "10-29", "30+"], by_coverage=True)
            .with_factor("territory", by_coverage=True)
            .with_factor("symbol", by_coverage=True, coverages=damage)
            .with_factor("limit", by_coverage=True, coverages=("BI", "UM"))
            .with_factor("deductible", by_coverage=True, coverages=damage)
            .with_factor("multi_vehicle"))


def homeowners(name: str = "Homeowners", state: str = "", line: str = "homeowners") -> Draft:
    """One dwelling a policy, all perils together, with a curve for the amount of insurance."""
    return (Draft(name, state, line).with_coverage("all perils")
            .with_variable("territory", [])
            .with_variable("amount_of_insurance", low=50_000, high=2_000_000)
            .with_variable("protection_class", [str(i) for i in range(1, 11)])
            .with_variable("construction", ["frame", "masonry", "fire resistive"])
            .with_variable("home_age", low=0, high=200, whole=True)
            .with_variable("deductible", ["500", "1000", "2500", "5000"])
            .with_variable("claims_3_years", low=0, high=20, whole=True)
            .with_factor("territory")
            .with_factor("amount_of_insurance", [50_000, 100_000, 200_000, 300_000, 500_000, 1_000_000, 2_000_000], curve=True, decimals=3)
            .with_factor(["protection_class", "construction"])
            .with_factor("home_age", ["0-5", "6-15", "16-30", "31+"])
            .with_factor("deductible")
            .with_factor("claims_3_years", [0, 1, "2+"]))


TEMPLATES: dict[str, Callable[..., Draft]] = {"blank": blank, "personal auto": personal_auto, "homeowners": homeowners}
