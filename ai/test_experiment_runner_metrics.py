import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from experiment_runner import (
    CLASS_NAMES,
    compute_metrics,
    update_confusion_matrix,
)


def test_confusion_orientation_rows_actual_cols_predicted():
    # actual class 1 predicted as class 2 twice
    targets = torch.tensor([1, 1])
    preds = torch.tensor([2, 2])
    cm = np.zeros((5, 5), dtype=np.int64)
    cm = update_confusion_matrix(cm, targets, preds, num_classes=5)
    assert cm[1, 2] == 2
    assert cm[2, 1] == 0
    assert cm.sum() == 2


def test_absent_class_has_zero_denominators():
    # only class 0 appears
    targets = torch.tensor([0, 0, 0, 0])
    preds = torch.tensor([0, 0, 0, 0])
    cm = np.zeros((5, 5), dtype=np.int64)
    cm = update_confusion_matrix(cm, targets, preds, num_classes=5)
    m = compute_metrics(cm, class_names=CLASS_NAMES)
    by_id = {r["class_id"]: r for r in m["per_class"]}
    assert by_id[2]["precision"] == 0.0
    assert by_id[2]["recall"] == 0.0
    assert by_id[2]["f1"] == 0.0
    assert by_id[2]["iou"] == 0.0
    assert by_id[2]["support"] == 0
    assert by_id[2]["predicted"] == 0


def test_invalid_negative_index_rejected():
    cm = np.zeros((5, 5), dtype=np.int64)
    try:
        update_confusion_matrix(cm, torch.tensor([0]), torch.tensor([-1]), num_classes=5)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_invalid_out_of_range_index_rejected():
    cm = np.zeros((5, 5), dtype=np.int64)
    try:
        update_confusion_matrix(cm, torch.tensor([5]), torch.tensor([0]), num_classes=5)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_aggregate_metrics():
    # 2x2 pixels: perfect class 0 and class 4, misses class 2 as 1
    targets = torch.tensor([0, 4, 2, 2])
    preds = torch.tensor([0, 4, 1, 2])
    cm = np.zeros((5, 5), dtype=np.int64)
    cm = update_confusion_matrix(cm, targets, preds, num_classes=5)
    m = compute_metrics(cm, class_names=CLASS_NAMES)
    assert m["total_pixels"] == 4
    assert m["correct_pixels"] == 3
    assert abs(m["pixel_accuracy"] - 0.75) < 1e-9
    by = {r["class_id"]: r for r in m["per_class"]}
    assert abs(by[2]["recall"] - 0.5) < 1e-9
    assert abs(by[1]["precision"] - 0.0) < 1e-9  # predicted class 1 but was wrong? wait
    # predicted class 1 once, but it was actually class 2 => fp for class 1=1,tp=0
    assert by[1]["tp"] == 0
    assert by[1]["fp"] == 1
    # minority 2/3 iou macro
    expected_minority_iou = (by[2]["iou"] + by[3]["iou"]) / 2
    assert abs(m["macro_iou_minority_2_3"] - expected_minority_iou) < 1e-9
    expected_damage_recall = (by[2]["recall"] + by[3]["recall"] + by[4]["recall"]) / 3
    assert abs(m["macro_recall_damage_2_4"] - expected_damage_recall) < 1e-9
    expected_fg_iou = (by[1]["iou"] + by[2]["iou"] + by[3]["iou"] + by[4]["iou"]) / 4
    assert abs(m["macro_iou_foreground_1_4"] - expected_fg_iou) < 1e-9


def main():
    tests = [
        test_confusion_orientation_rows_actual_cols_predicted,
        test_absent_class_has_zero_denominators,
        test_invalid_negative_index_rejected,
        test_invalid_out_of_range_index_rejected,
        test_aggregate_metrics,
    ]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {e}")
    print(f"{len(tests)-failed}/{len(tests)} tests passed")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
