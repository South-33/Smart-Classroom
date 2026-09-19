import pytest

from smartcampus.passage.training.metrics import probability_metrics


def test_perfect_predictions_and_empty_evaluation():
    metrics = probability_metrics([0, 1], [0, 1])
    assert metrics["brier"] == metrics["ece"] == 0
    assert metrics["reliability"][-1]["count"] == 1
    assert probability_metrics([], [])["brier"] is None


def test_confident_errors_are_distinguished_from_accuracy():
    metrics = probability_metrics([0.9, 0.1], [0, 1])
    assert metrics["brier"] == pytest.approx(0.81)
    assert metrics["ece"] == pytest.approx(0.9)
    assert probability_metrics([0.5, 0.5], [0, 1])["ece"] == 0


def test_invalid_probabilities_fail():
    with pytest.raises(ValueError):
        probability_metrics([float("nan")], [0])
