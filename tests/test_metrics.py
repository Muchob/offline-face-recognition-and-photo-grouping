import pytest

from src.evaluation.metrics import evaluate_clustering


def test_perfect_clustering_scores():
    """Perfectly matching groups should receive scores of 1."""

    true_labels = [0, 0, 1, 1, 2, 2]
    predicted_labels = [5, 5, 3, 3, 8, 8]

    results = evaluate_clustering(true_labels, predicted_labels)

    assert results["ARI"] == pytest.approx(1.0)
    assert results["NMI"] == pytest.approx(1.0)


def test_evaluation_rejects_different_label_lengths():
    """Different numbers of labels should raise an error."""

    with pytest.raises(ValueError):
        evaluate_clustering([0, 1], [0])


def test_evaluation_rejects_empty_labels():
    """Empty inputs should raise an error."""

    with pytest.raises(ValueError):
        evaluate_clustering([], [])
