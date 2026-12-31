import json

import pytest

import privacy
from conftest import ROOT

CASES = json.loads((ROOT / "data/personal_details_cases.json").read_text(encoding="utf-8"))["cases"]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])
def test_personal_details_are_masked(case):
    masked, found = privacy.mask(case["text"])
    assert sorted(found) == sorted(case["kinds"])
    for secret in case["must_not_remain"]:
        assert secret not in masked


@pytest.mark.parametrize("text", [
    "We agreed to spend Rs 120,000 but the campaign used $1,200 more.",
    "Order 4000123412341235 is late.",
    "The A5 flyer needs 300 dpi by 15 January 2027.",
    "Hi team, the site is down. Thanks.",
])
def test_ordinary_text_is_left_alone(text):
    assert privacy.mask(text) == (text, {})


def test_masking_twice_changes_nothing():
    once, _ = privacy.mask("Mail nimal@example.com, password is Abc123")
    assert privacy.mask(once) == (once, {})
