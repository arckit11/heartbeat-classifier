import numpy as np
import pytest

from heartbeat.bootstrap import confusion
from heartbeat.evaluate import largest_patient_share, markdown, metrics, score
from heartbeat.settings import load_settings

N, S, V, F = 0, 1, 2, 3
# Ten beats, worked out by hand.
TRUE = np.array([N, N, N, N, S, S, V, V, F, N])
PREDICTED = np.array([N, N, N, S, S, N, V, N, N, N])


def test_confusion_has_true_classes_in_rows() -> None:
    assert confusion(TRUE, PREDICTED).tolist() == [
        [4, 1, 0, 0],  # five N: four found, one called S
        [1, 1, 0, 0],  # two S: one found
        [1, 0, 1, 0],  # two V: one found
        [1, 0, 0, 0],  # one F: called N
    ]


def test_scores_match_the_hand_worked_values() -> None:
    result = metrics(confusion(TRUE, PREDICTED))
    np.testing.assert_allclose(result["recall"], [4 / 5, 1 / 2, 1 / 2, 0])
    np.testing.assert_allclose(result["precision"], [4 / 7, 1 / 2, 1, np.nan])
    np.testing.assert_allclose(result["f1"], [2 / 3, 1 / 2, 2 / 3, 0])
    assert result["macro_f1"] == pytest.approx(11 / 24)
    assert result["accuracy"] == pytest.approx(6 / 10)


def test_report_is_json_ready_and_leads_with_the_classes() -> None:
    patients = np.array(["a", "b"] * 5)
    result = score(TRUE, PREDICTED, patients, load_settings())
    assert result["classes"]["F"]["precision"] is None  # never predicted
    assert result["confusion_row_percent"][0] == [80.0, 20.0, 0.0, 0.0]
    assert result["patients"] == 2
    text = markdown("Test", result)
    assert text.index("| N |") < text.index("Macro F1") < text.index("Accuracy")


def test_share_of_each_class_from_its_biggest_patient() -> None:
    true = np.array([N, N, N, S, S, V])
    patients = np.array(["a", "a", "b", "b", "b", "a"])
    assert largest_patient_share(true, patients) == [0.6667, 1.0, 1.0, None]
