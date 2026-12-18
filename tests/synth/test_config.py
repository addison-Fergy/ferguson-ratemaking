"""Generator step 1: line template and carrier file."""
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from ferguson_ratemaking.synth import SIZE_LADDER, ConfigError, load_carrier, load_template
from ferguson_ratemaking.synth.config import carrier_from_dict, validate_carrier, validate_template

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "src/ferguson_ratemaking/synth/templates/ca_personal_auto.json"


def test_example_carrier_loads():
    carrier, template = load_carrier("ca_auto_example")
    assert carrier.policies == 20_000 and carrier.years_history == 8 and carrier.rate_changes == 6
    assert template.state == carrier.state == "CA"
    assert "SYNTHETIC" in carrier.label


def test_carrier_round_trips_through_json():
    carrier, _ = load_carrier("ca_auto_example")
    assert carrier_from_dict(json.loads(carrier.to_json())) == carrier


def test_template_targets_come_from_the_filed_exhibit():
    t = load_template("ca_personal_auto")
    plan = json.loads((ROOT / "tests/data/ca_classplan_aig_2019.json").read_text())
    s = plan["coverages"]["BI"]["sheets"]["Persistency"]
    assert dict(zip(t.variable("persistency").levels, t.variable("persistency").target)) == \
        pytest.approx(dict(zip(s["levels"], s["distribution"])), abs=1e-6)
    take = {c["code"]: c["take_up"] for c in t.coverages}
    assert take["BI"] == 1 and 0.5 < take["MP"] < 0.51 and take["Coll"] < take["Comp"] < 1


def test_template_rebuilds_from_its_script(tmp_path):
    out = tmp_path / "t.json"
    subprocess.run([sys.executable, str(ROOT / "scripts/build_ca_auto_template.py"),
                    str(ROOT / "tests/data/ca_classplan_aig_2019.json"), str(out)], check=True, capture_output=True)
    assert out.read_text() == TEMPLATE.read_text()


@pytest.mark.parametrize("change, message", [
    (dict(retention=1.2), "retention must be a share"),
    (dict(rate_changes=9), "cannot exceed years_history"),
    (dict(years_history=3), "years_history must be 5 to 15"),
    (dict(term_mix={6: 0.5, 12: 0.4}), "must add to 1"),
    (dict(term_mix={6: 0.5, 24: 0.5}), "does not allow"),
    (dict(state="TX"), "does not match template state"),
    (dict(policies=50), "policies must be between"),
])
def test_bad_carrier_settings_are_caught(change, message):
    carrier, template = load_carrier("ca_auto_example")
    problems = validate_carrier(replace(carrier, **change), template)
    assert any(message in p for p in problems), problems


def test_every_problem_is_reported_at_once(tmp_path):
    carrier, _ = load_carrier("ca_auto_example")
    d = json.loads(carrier.to_json())
    d.update(retention=2, rate_changes=20)
    f = tmp_path / "bad.json"
    f.write_text(json.dumps(d))
    with pytest.raises(ConfigError) as e:
        load_carrier(f)
    assert len(e.value.problems) == 2


def test_unknown_and_missing_fields():
    with pytest.raises(ConfigError, match="unknown field 'colour'.*\n.*missing field 'seed'"):
        carrier_from_dict({"name": "x", "template": "ca_personal_auto", "state": "CA", "policies": 1000,
                           "years_history": 5, "history_start": "2020-01-01", "annual_growth": 0, "retention": 0.8,
                           "rate_changes": 1, "term_mix": {"12": 1}, "colour": "red"})


def test_bad_template_is_caught():
    t = load_template("ca_personal_auto")
    v = t.variables[0]
    broken = replace(t, variables=[replace(v, target=[x * 2 for x in v.target], loadings={"location": 1.2})]
                     + t.variables[1:])
    problems = validate_template(broken)
    assert any("add to 1" in p for p in problems) and any("squared loadings" in p for p in problems)


def test_size_ladder_spans_thin_to_fully_credible():
    assert SIZE_LADDER[0] == 500 and SIZE_LADDER[-1] == 500_000
    carrier, _ = load_carrier("ca_auto_example")
    assert carrier.resized(500).policies == 500
