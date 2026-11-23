"""Unit tests of the retrain gate: pure functions, no MLflow and no data needed."""
from taxi.retrain import relative_gain, should_promote, summary

MIN_GAIN = 0.02  # the value set in params.yaml


def test_candidate_1_percent_better_is_rejected():
    assert relative_gain(99.0, 100.0) == 0.01
    assert not should_promote(99.0, 100.0, MIN_GAIN)


def test_candidate_5_percent_better_is_promoted():
    assert relative_gain(95.0, 100.0) == 0.05
    assert should_promote(95.0, 100.0, MIN_GAIN)


def test_worse_candidate_is_rejected():
    assert relative_gain(105.0, 100.0) == -0.05
    assert not should_promote(105.0, 100.0, MIN_GAIN)


def test_gain_of_exactly_2_percent_is_promoted():
    # The rule is "at least 2% better", so the bound is included (>=).
    # 98 and 100 are chosen so that (100 - 98) / 100 is exactly the float 0.02:
    # with values like 9.8 and 10, rounding could put the gain a hair below 0.02.
    assert relative_gain(98.0, 100.0) == MIN_GAIN
    assert should_promote(98.0, 100.0, MIN_GAIN)
    assert should_promote(9.8, 10.0, MIN_GAIN)
    assert not should_promote(9.800001, 10.0, MIN_GAIN)


def test_perfect_production_is_never_replaced():
    # A production MAE of 0 cannot be improved: no division by zero, no promotion.
    assert relative_gain(0.0, 0.0) == 0.0
    assert not should_promote(0.0, 0.0, MIN_GAIN)


def test_summary_shows_the_measured_gain():
    r = {"candidate_mae": 9.5, "production_mae": 10.0, "relative_gain": 0.05, "min_gain": 0.02,
         "promoted": True, "version": 3}
    assert summary(r) == "candidate MAE 9.500 | production MAE 10.000 | gain +5.0% (min 2%) | PROMOTED to v3"
