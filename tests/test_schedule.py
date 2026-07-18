"""Daily-schedule safety: the plan must NEVER invent a time of day. Frequency alone
('twice a day') stays unscheduled; only an explicitly written time gets a slot."""
from app import _build_daily_plan, _med_timing


def _slots_for(instructions):
    kind, info = _med_timing(instructions)
    return kind, info


def test_frequency_only_is_not_slotted():
    # The core safety property: "twice a day" must NOT become morning+night.
    kind, info = _slots_for("Take one tablet twice a day")
    assert kind == "unscheduled"
    assert info == "twice a day"


def test_once_daily_is_not_forced_to_morning():
    kind, info = _slots_for("Take once daily")
    assert kind == "unscheduled"
    assert info == "once a day"


def test_three_times_daily_not_expanded():
    kind, info = _slots_for("three times a day")
    assert kind == "unscheduled"
    assert info == "three times a day"


def test_explicit_morning_is_slotted():
    kind, info = _slots_for("Take one tablet in the morning")
    assert kind == "explicit"
    assert info == {"morning"}


def test_explicit_night_is_slotted():
    kind, info = _slots_for("Take at bedtime")
    assert kind == "explicit"
    assert "night" in info


def test_clock_times_are_slotted():
    kind, info = _slots_for("Take at 8am and 9pm")
    assert kind == "explicit"
    assert info == {"morning", "night"}


def test_as_needed_is_as_directed():
    kind, _ = _slots_for("Take as needed for pain")
    assert kind == "as_needed"


def test_no_timing_info_is_unspecified():
    kind, info = _slots_for("Take with a full glass of water")
    assert kind == "unspecified"
    assert info == ""


def test_build_plan_places_only_explicit_meds():
    items = [
        {"name": "Amoxicillin", "instructions": "twice a day"},
        {"name": "Vitamin D", "instructions": "one in the morning"},
        {"name": "Paracetamol", "instructions": "as needed for pain"},
    ]
    plan, as_directed, unscheduled = _build_daily_plan(items)
    assert plan["morning"] == ["Vitamin D"]
    assert plan["afternoon"] == [] and plan["night"] == []
    assert as_directed == ["Paracetamol"]
    assert ("Amoxicillin", "twice a day") in unscheduled


def test_lab_results_excluded_from_plan():
    items = [{"name": "Glucose", "dosage": "184 mg/dL (ref 70-100)",
              "instructions": "This value is HIGH"}]
    plan, as_directed, unscheduled = _build_daily_plan(items)
    assert not any(plan.values())
    assert as_directed == [] and unscheduled == []


def test_drug_name_ending_in_am_not_slotted_to_morning():
    # "Diazepam" ends in 'am' — must not trigger the morning scan (name excluded).
    items = [{"name": "Diazepam", "instructions": "twice a day"}]
    plan, _, unscheduled = _build_daily_plan(items)
    assert plan["morning"] == []
    assert unscheduled and unscheduled[0][0] == "Diazepam"


def test_empty_items_yield_empty_plan():
    plan, as_directed, unscheduled = _build_daily_plan([])
    assert not any(plan.values())
    assert as_directed == [] and unscheduled == []
