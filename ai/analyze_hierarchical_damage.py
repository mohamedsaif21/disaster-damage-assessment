import argparse
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from dataset_change_aware import XBDChangeAwareDataset
from unet_change_aware import UNetChangeAware


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_ROOT = r"D:\Projects\Datasets\xBD"

VAL_CSV = os.path.join(
    DATASET_ROOT,
    "splits",
    "val.csv"
)

CHECKPOINT_PATH = (
    r"ai\checkpoints\best_model_change_aware.pth"
)

# Corrected outputs are written to a new, clearly named directory.
# The original r"outputs\hierarchical_analysis" directory (which
# contains the corrupted severity metrics) is intentionally left
# untouched. Override with --output-dir.
DEFAULT_OUTPUT_DIR = (
    r"outputs\hierarchical_analysis_corrected"
)

IMAGE_SIZE = 256
BATCH_SIZE = 2
NUM_CLASSES = 5

CLASS_NAMES = {
    0: "Background",
    1: "No Damage",
    2: "Minor Damage",
    3: "Major Damage",
    4: "Destroyed"
}

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# HIERARCHICAL CLASS MAPPINGS
# ============================================================

# LEVEL 1
# 0 = Background
# 1 = Building
#
# Original:
# 0 -> Background
# 1,2,3,4 -> Building

BUILDING_MAP = {
    0: 0,
    1: 1,
    2: 1,
    3: 1,
    4: 1
}


# LEVEL 2
# 0 = No Damage
# 1 = Damage
#
# Background is excluded from this analysis.
#
# Original:
# 1 -> No Damage
# 2,3,4 -> Damage

DAMAGE_MAP = {
    1: 0,
    2: 1,
    3: 1,
    4: 1
}


# LEVEL 3
# Damage severity.
#
# Ground-truth severity is evaluated only on pixels whose
# ground truth is a damage class.
#
# Original -> severity space:
# 2 -> 0 (Minor)
# 3 -> 1 (Major)
# 4 -> 2 (Destroyed)
#
# Background (0) and No Damage (1) predictions are NOT valid
# severity labels. They are collected into a dedicated
# "Missed Damage" category (3) so they are never counted as a
# real severity class. This also prevents negative indices,
# which would wrap around during confusion-matrix indexing.

SEVERITY_MISSED_ID = 3

SEVERITY_NUM_CLASSES = 4

SEVERITY_CLASS_NAMES = [
    "Minor",
    "Major",
    "Destroyed",
    "Missed Damage"
]


# ============================================================
# METRIC FUNCTION
# ============================================================

def calculate_metrics(
    targets,
    predictions,
    num_classes
):

    targets = np.asarray(targets)
    predictions = np.asarray(predictions)

    # Guard against indices outside [0, num_classes). Negative
    # predictions are not valid labels: numpy would wrap them
    # around (e.g. -1 -> num_classes - 1) and silently corrupt
    # the confusion matrix.
    if targets.size > 0 and (
        targets.min() < 0
        or targets.max() >= num_classes
    ):

        raise ValueError(
            "targets contain values outside "
            f"[0, {num_classes})"
        )

    if predictions.size > 0 and (
        predictions.min() < 0
        or predictions.max() >= num_classes
    ):

        raise ValueError(
            "predictions contain values outside "
            f"[0, {num_classes}); negative or out-of-range "
            "indices are not valid labels"
        )

    confusion = np.zeros(
        (num_classes, num_classes),
        dtype=np.int64
    )

    for actual, predicted in zip(
        targets,
        predictions
    ):

        confusion[
            actual,
            predicted
        ] += 1

    metrics = []

    for class_id in range(
        num_classes
    ):

        tp = confusion[
            class_id,
            class_id
        ]

        fp = (
            confusion[:, class_id].sum()
            - tp
        )

        fn = (
            confusion[class_id, :].sum()
            - tp
        )

        precision_denominator = (
            tp + fp
        )

        recall_denominator = (
            tp + fn
        )

        union = (
            tp + fp + fn
        )

        precision = (
            tp / precision_denominator
            if precision_denominator > 0
            else 0.0
        )

        recall = (
            tp / recall_denominator
            if recall_denominator > 0
            else 0.0
        )

        f1_denominator = (
            precision + recall
        )

        f1 = (
            2 * precision * recall
            / f1_denominator
            if f1_denominator > 0
            else 0.0
        )

        iou = (
            tp / union
            if union > 0
            else 0.0
        )

        metrics.append(
            {
                "class_id": class_id,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "iou": iou
            }
        )

    return (
        pd.DataFrame(metrics),
        confusion
    )


# ============================================================
# CONVERT ORIGINAL LABELS TO HIERARCHICAL LABELS
# ============================================================

def convert_building_labels(labels):

    converted = np.zeros_like(
        labels
    )

    for original, new in BUILDING_MAP.items():

        converted[
            labels == original
        ] = new

    return converted


def convert_damage_labels(labels):

    # Only labels 1-4 are relevant.
    mask = labels != 0

    filtered = labels[
        mask
    ]

    converted = np.zeros_like(
        filtered
    )

    for original, new in DAMAGE_MAP.items():

        converted[
            filtered == original
        ] = new

    return (
        filtered,
        converted
    )


def convert_severity_targets(targets):
    """Map ground-truth damage labels into the severity space.

    ``targets`` must already be restricted to damage pixels
    (classes 2, 3, 4). Minor -> 0, Major -> 1, Destroyed -> 2.
    """

    targets = np.asarray(targets)

    return targets - 2


def convert_severity_predictions(predictions):
    """Map five-class predictions into the severity space.

    Damage predictions map to Minor (0), Major (1) and
    Destroyed (2). Background (0) and No Damage (1) predictions
    are not valid severity labels; they map to the dedicated
    "Missed Damage" category (3) and are never counted as a real
    severity class. This avoids negative indices, which numpy
    would otherwise wrap around during confusion-matrix indexing.
    """

    predictions = np.asarray(predictions)

    severity = np.full(
        predictions.shape,
        SEVERITY_MISSED_ID,
        dtype=np.int64
    )

    damage_mask = predictions >= 2

    severity[damage_mask] = (
        predictions[damage_mask] - 2
    )

    return severity


def compute_severity_metrics(targets, predictions):
    """Compute severity metrics over damaged ground-truth pixels.

    Only pixels whose ground truth is a damage class (>= 2) are
    evaluated. Ground-truth severity is mapped to
    Minor/Major/Destroyed (0/1/2); background and no-damage
    predictions are mapped to "Missed Damage" (3).

    Returns ``(metrics_dataframe, confusion_matrix)`` where the
    confusion matrix is oriented as ``[actual, predicted]``.
    """

    targets = np.asarray(targets)
    predictions = np.asarray(predictions)

    severity_mask = targets >= 2

    severity_targets = convert_severity_targets(
        targets[severity_mask]
    )

    severity_predictions = convert_severity_predictions(
        predictions[severity_mask]
    )

    severity_metrics, severity_confusion = (
        calculate_metrics(
            severity_targets,
            severity_predictions,
            SEVERITY_NUM_CLASSES
        )
    )

    severity_metrics["class_name"] = (
        SEVERITY_CLASS_NAMES
    )

    return (
        severity_metrics,
        severity_confusion
    )


# ============================================================
# CLI
# ============================================================

def parse_args(argv=None):

    parser = argparse.ArgumentParser(
        description=(
            "Hierarchical damage analysis with corrected "
            "severity metrics."
        )
    )

    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help=(
            "Directory for generated outputs. Defaults to a "
            "new, clearly named directory so the original "
            "outputs/hierarchical_analysis outputs (with the "
            "buggy severity metrics) are never overwritten."
        )
    )

    return parser.parse_args(argv)


# ============================================================
# MAIN
# ============================================================

def main():

    args = parse_args()

    output_dir = args.output_dir

    os.makedirs(
        output_dir,
        exist_ok=True
    )

    print("=" * 75)
    print("HIERARCHICAL DAMAGE ANALYSIS")
    print("=" * 75)

    print()
    print("Device    :", DEVICE)
    print("Checkpoint:", CHECKPOINT_PATH)
    print("Validation:", VAL_CSV)
    print("Output dir:", output_dir)

    # --------------------------------------------------------
    # DATASET
    # --------------------------------------------------------

    dataset = XBDChangeAwareDataset(
        DATASET_ROOT,
        VAL_CSV,
        image_size=IMAGE_SIZE
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print()
    print(
        "Validation samples:",
        len(dataset)
    )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = UNetChangeAware(
        in_channels=9,
        num_classes=NUM_CLASSES
    ).to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print(
        "Loaded checkpoint epoch:",
        checkpoint["epoch"]
    )

    # --------------------------------------------------------
    # COLLECT ALL PIXELS
    # --------------------------------------------------------

    all_targets = []
    all_predictions = []

    with torch.no_grad():

        for batch_index, (
            images,
            targets
        ) in enumerate(loader):

            images = images.to(
                DEVICE
            )

            outputs = model(
                images
            )

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            targets_np = (
                targets
                .numpy()
                .reshape(-1)
            )

            predictions_np = (
                predictions
                .cpu()
                .numpy()
                .reshape(-1)
            )

            all_targets.append(
                targets_np
            )

            all_predictions.append(
                predictions_np
            )

            if (
                batch_index + 1
            ) % 25 == 0:

                print(
                    f"Processed "
                    f"{batch_index + 1}/"
                    f"{len(loader)} batches"
                )

    targets = np.concatenate(
        all_targets
    )

    predictions = np.concatenate(
        all_predictions
    )

    # ========================================================
    # LEVEL 1 — BUILDING DETECTION
    # ========================================================

    print()
    print("=" * 75)
    print("LEVEL 1 — BACKGROUND vs BUILDING")
    print("=" * 75)

    building_targets = (
        convert_building_labels(
            targets
        )
    )

    building_predictions = (
        convert_building_labels(
            predictions
        )
    )

    building_metrics, building_confusion = (
        calculate_metrics(
            building_targets,
            building_predictions,
            2
        )
    )

    building_metrics["class_name"] = [
        "Background",
        "Building"
    ]

    print()

    for _, row in building_metrics.iterrows():

        print(
            f"{row['class_name']:<15}"
            f" Precision {row['precision']:.4f}"
            f" Recall {row['recall']:.4f}"
            f" F1 {row['f1']:.4f}"
            f" IoU {row['iou']:.4f}"
        )

    print()
    print("Confusion Matrix:")
    print(building_confusion)

    # ========================================================
    # LEVEL 2 — NO DAMAGE vs DAMAGE
    # ========================================================

    print()
    print("=" * 75)
    print("LEVEL 2 — NO DAMAGE vs DAMAGE")
    print("=" * 75)

    (
        damage_original_targets,
        damage_targets
    ) = convert_damage_labels(
        targets
    )

    (
        damage_original_predictions,
        damage_predictions
    ) = convert_damage_labels(
        predictions
    )

    # Important:
    # Both target and prediction must refer to
    # the same pixels.
    #
    # We therefore use the original target's
    # non-background mask for both.

    building_pixel_mask = (
        targets != 0
    )

    damage_targets = np.where(
        targets[building_pixel_mask] == 1,
        0,
        1
    )

    damage_predictions = np.where(
        predictions[building_pixel_mask] == 1,
        0,
        1
    )

    damage_metrics, damage_confusion = (
        calculate_metrics(
            damage_targets,
            damage_predictions,
            2
        )
    )

    damage_metrics["class_name"] = [
        "No Damage",
        "Damage"
    ]

    print()

    for _, row in damage_metrics.iterrows():

        print(
            f"{row['class_name']:<15}"
            f" Precision {row['precision']:.4f}"
            f" Recall {row['recall']:.4f}"
            f" F1 {row['f1']:.4f}"
            f" IoU {row['iou']:.4f}"
        )

    print()
    print("Confusion Matrix:")
    print(damage_confusion)

    # ========================================================
    # LEVEL 3 — MINOR vs MAJOR vs DESTROYED
    # ========================================================

    print()
    print("=" * 75)
    print("LEVEL 3 — DAMAGE SEVERITY")
    print("=" * 75)

    severity_metrics, severity_confusion = (
        compute_severity_metrics(
            targets,
            predictions
        )
    )

    print()

    for _, row in severity_metrics.iterrows():

        print(
            f"{row['class_name']:<18}"
            f" Precision {row['precision']:.4f}"
            f" Recall {row['recall']:.4f}"
            f" F1 {row['f1']:.4f}"
            f" IoU {row['iou']:.4f}"
        )

    print()
    print("Confusion Matrix:")
    print(severity_confusion)

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    building_metrics.to_csv(
        os.path.join(
            output_dir,
            "building_metrics.csv"
        ),
        index=False
    )

    damage_metrics.to_csv(
        os.path.join(
            output_dir,
            "damage_detection_metrics.csv"
        ),
        index=False
    )

    severity_metrics.to_csv(
        os.path.join(
            output_dir,
            "severity_metrics.csv"
        ),
        index=False
    )

    pd.DataFrame(
        building_confusion,
        index=[
            "Background",
            "Building"
        ],
        columns=[
            "Background",
            "Building"
        ]
    ).to_csv(
        os.path.join(
            output_dir,
            "building_confusion_matrix.csv"
        )
    )

    pd.DataFrame(
        damage_confusion,
        index=[
            "No Damage",
            "Damage"
        ],
        columns=[
            "No Damage",
            "Damage"
        ]
    ).to_csv(
        os.path.join(
            output_dir,
            "damage_confusion_matrix.csv"
        )
    )

    pd.DataFrame(
        severity_confusion,
        index=[
            "Minor",
            "Major",
            "Destroyed",
            "Missed Damage"
        ],
        columns=[
            "Minor",
            "Major",
            "Destroyed",
            "Missed Damage"
        ]
    ).to_csv(
        os.path.join(
            output_dir,
            "severity_confusion_matrix.csv"
        )
    )

    # ========================================================
    # COMPLETE
    # ========================================================

    print()
    print("=" * 75)
    print("HIERARCHICAL ANALYSIS COMPLETE")
    print("=" * 75)

    print()
    print("Saved to:")
    print(output_dir)


if __name__ == "__main__":
    main()