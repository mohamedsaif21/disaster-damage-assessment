import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from analyze_hierarchical_damage import (
    SEVERITY_CLASS_NAMES,
    SEVERITY_MISSED_ID,
    SEVERITY_NUM_CLASSES,
    calculate_metrics,
    compute_severity_metrics,
    convert_severity_predictions,
    convert_severity_targets,
)


def expect_value_error(callable_):
    try:
        callable_()
    except ValueError:
        return True
    raise AssertionError("Expected ValueError was not raised")


def test_convert_severity_targets_maps_damage_classes():
    targets = np.array([2, 3, 4, 2, 4])
    expected = np.array([0, 1, 2, 0, 2])
    assert np.array_equal(convert_severity_targets(targets), expected)


def test_convert_severity_predictions_maps_valid_classes():
    predictions = np.array([2, 3, 4])
    expected = np.array([0, 1, 2])
    assert np.array_equal(
        convert_severity_predictions(predictions), expected
    )


def test_convert_severity_predictions_never_negative():
    predictions = np.array([0, 1, 2, 3, 4, 0, 1])
    severity = convert_severity_predictions(predictions)
    assert severity.min() >= 0
    assert severity.max() < SEVERITY_NUM_CLASSES
    assert np.array_equal(
        severity, np.array([3, 3, 0, 1, 2, 3, 3])
    )
    assert severity[0] == SEVERITY_MISSED_ID
    assert severity[1] == SEVERITY_MISSED_ID


def test_confusion_matrix_orientation_is_actual_by_predicted():
    targets = np.array([0, 1, 2, 2])
    predictions = np.array([0, 1, 2, 0])
    _, confusion = calculate_metrics(targets, predictions, 4)
    expected = np.array(
        [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [1, 0, 1, 0],
            [0, 0, 0, 0],
        ]
    )
    assert np.array_equal(confusion, expected)
    assert confusion[2, 0] == 1
    assert confusion[0, 2] == 0
    assert confusion.sum() == targets.size


def test_severity_background_prediction_is_missed_not_destroyed():
    targets = np.array([2])
    predictions = np.array([0])
    metrics, confusion = compute_severity_metrics(targets, predictions)
    assert confusion[0, SEVERITY_MISSED_ID] == 1
    assert confusion[0, 2] == 0
    minor = metrics.iloc[0]
    assert minor["recall"] == 0.0
    assert minor["iou"] == 0.0


def test_severity_no_damage_prediction_is_missed():
    targets = np.array([3])
    predictions = np.array([1])
    _, confusion = compute_severity_metrics(targets, predictions)
    assert confusion[1, SEVERITY_MISSED_ID] == 1
    assert confusion[1, 2] == 0


def test_compute_severity_metrics_end_to_end():
    targets = np.array([0, 1, 2, 3, 4, 2])
    predictions = np.array([0, 1, 2, 1, 4, 0])
    metrics, confusion = compute_severity_metrics(targets, predictions)
    assert confusion.sum() == 4
    assert confusion[0, 0] == 1
    assert confusion[0, SEVERITY_MISSED_ID] == 1
    assert confusion[1, SEVERITY_MISSED_ID] == 1
    assert confusion[2, 2] == 1
    assert confusion[1, 2] == 0
    assert list(metrics["class_name"]) == SEVERITY_CLASS_NAMES


def test_zero_denominator_classes_return_zero():
    targets = np.array([0, 1, 2])
    predictions = np.array([0, 1, 2])
    metrics, confusion = calculate_metrics(targets, predictions, 4)
    assert confusion[3].sum() == 0
    assert confusion[:, 3].sum() == 0
    missed = metrics.iloc[SEVERITY_MISSED_ID]
    assert missed["precision"] == 0.0
    assert missed["recall"] == 0.0
    assert missed["f1"] == 0.0
    assert missed["iou"] == 0.0


def test_calculate_metrics_rejects_negative_predictions():
    expect_value_error(
        lambda: calculate_metrics(
            np.array([0]), np.array([-1]), 4
        )
    )


def test_calculate_metrics_rejects_out_of_range_indices():
    expect_value_error(
        lambda: calculate_metrics(
            np.array([0]), np.array([4]), 4
        )
    )
    expect_value_error(
        lambda: calculate_metrics(
            np.array([4]), np.array([0]), 4
        )
    )


def test_severity_constants():
    assert SEVERITY_CLASS_NAMES == [
        "Minor",
        "Major",
        "Destroyed",
        "Missed Damage",
    ]
    assert SEVERITY_NUM_CLASSES == 4
    assert SEVERITY_MISSED_ID == 3


def main():
    tests = [
        (name, obj)
        for name, obj in sorted(globals().items())
        if name.startswith("test_") and callable(obj)
    ]

    failures = 0

    for name, test in tests:
        try:
            test()
            print(f"PASS {name}")
        except Exception as exc:
            failures += 1
            print(f"FAIL {name}: {exc}")

    print()
    print(f"{len(tests) - failures}/{len(tests)} tests passed")

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
