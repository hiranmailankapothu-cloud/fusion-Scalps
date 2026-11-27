import os
os.environ["YOLO_AUTOINSTALL"] = "False"
import sys
import csv
import json
import hashlib
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)

# Paths
BACKEND_DIR = Path(__file__).resolve().parent
MODELS_DIR = BACKEND_DIR / "models"
EVAL_DIR = BACKEND_DIR / "production_evaluation"
EVAL_DIR.mkdir(exist_ok=True, parents=True)

sys.path.insert(0, str(BACKEND_DIR))
import ml_model

# Manifest path
TEST_MANIFEST_PATH = Path(r"C:\Users\akash\Downloads\fusion-scalp (1)\dth fusions\dth fusions\Fusion-scalp\backend\dth\publication_pipeline\manifests\test_manifest.csv")

def compute_sha256(filepath):
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest().upper()

def main():
    print("=" * 70)
    print("PRODUCTION MODEL REPRODUCIBLE EVALUATION")
    print("=" * 70)

    # 1. Verify Active Checkpoint Integrity
    active_ckpt_path = MODELS_DIR / "best_full_roi_fusion.pth"
    sha256_hash = compute_sha256(active_ckpt_path)
    expected_hash = "5EA3F7C05CB10233EC4128817DD9267446D0BE993E65F3E601B96333DEE2088F"
    print(f"Active Checkpoint: {active_ckpt_path.name}")
    print(f"Active Checkpoint SHA256: {sha256_hash}")
    assert sha256_hash == expected_hash, f"SHA256 Mismatch! {sha256_hash} != {expected_hash}"
    print("[PASS] Active checkpoint SHA256 matches expected original hash.")

    # Check experimental 5-class checkpoint exists and remains untouched
    exp_ckpt_path = MODELS_DIR / "best_full_roi_fusion_with_normal.pth"
    assert exp_ckpt_path.exists(), "Experimental checkpoint missing!"
    print(f"[PASS] Experimental 5-class checkpoint safely stored at: {exp_ckpt_path.name} ({exp_ckpt_path.stat().st_size} bytes)")

    # 2. Verify Production Model Loading in ml_model
    print("\nVerifying production model architecture & class mapping in ml_model.py...")
    print(f"ml_model.CLASSES: {ml_model.CLASSES}")
    assert ml_model.CLASSES == [
        "Alopecia Areata",
        "Contact Dermatitis",
        "Folliculitis",
        "Lichen Planus"
    ], f"Unexpected CLASSES: {ml_model.CLASSES}"
    assert len(ml_model.CLASSES) == 4, "Number of classes must be 4!"

    # Verify model layer shape
    out_features = ml_model.convnext_model.classifier[3].out_features
    in_features = ml_model.convnext_model.classifier[3].in_features
    print(f"Production classifier[3]: Linear(in_features={in_features}, out_features={out_features})")
    assert out_features == 4, f"Output features must be 4, found {out_features}!"
    assert in_features == 256, f"Input features must be 256, found {in_features}!"
    print("[PASS] Production model verified as FullImageROIFusion(num_classes=4).")

    # 3. Load Independent 480-image Disease Test Set
    print("\nLoading independent 480-image disease test set from test_manifest.csv...")
    assert TEST_MANIFEST_PATH.exists(), f"Test manifest not found at: {TEST_MANIFEST_PATH}"
    with open(TEST_MANIFEST_PATH, "r", encoding="utf-8") as f:
        test_rows = list(csv.DictReader(f))

    print(f"Total test rows in manifest: {len(test_rows)}")
    assert len(test_rows) == 480, f"Expected 480 test rows, found {len(test_rows)}!"

    class_counts = {}
    for r in test_rows:
        d = r["disease"]
        class_counts[d] = class_counts.get(d, 0) + 1
        assert Path(r["file_path"]).exists(), f"Missing file: {r['file_path']}"
    print(f"Class distribution: {class_counts}")
    for c in ml_model.CLASSES:
        assert class_counts.get(c) == 120, f"Class {c} does not have exactly 120 samples!"
    print("[PASS] All 480 test images exist on disk and are balanced (120 per class).")

    # 4. Evaluate using exact production pipeline (ml_model.predict_image)
    print("\nRunning production inference on all 480 test images...")
    predictions_records = []
    y_true = []
    y_pred = []
    confidences = []

    for idx, r in enumerate(test_rows, 1):
        file_path = Path(r["file_path"])
        true_class = r["disease"]

        # Run exact production prediction
        result = ml_model.predict_image(file_path)
        pred_class = result["disease"]
        conf = result["confidence"]
        is_correct = (pred_class == true_class)

        y_true.append(true_class)
        y_pred.append(pred_class)
        confidences.append(conf)

        predictions_records.append({
            "image_filename": file_path.name,
            "true_class": true_class,
            "predicted_class": pred_class,
            "confidence": round(conf, 6),
            "confidence_percent": round(conf * 100, 2),
            "correct": is_correct,
            "yolo_detected": result["yolo_detected"]
        })

        if idx % 120 == 0 or idx == len(test_rows):
            print(f"  Evaluated {idx}/480 images...")

    # 5. Compute Comprehensive Metrics
    print("\nComputing evaluation metrics...")
    acc = accuracy_score(y_true, y_pred)
    
    # Per-class metrics
    p_per_class, r_per_class, f1_per_class, support_per_class = precision_recall_fscore_support(
        y_true, y_pred, labels=ml_model.CLASSES, zero_division=0
    )

    # Macro metrics
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )

    # Weighted metrics
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=ml_model.CLASSES)

    # Classification report
    clf_report = classification_report(y_true, y_pred, target_names=ml_model.CLASSES, digits=4)

    print("\n" + "=" * 70)
    print(f"OVERALL ACCURACY: {acc * 100:.2f}% ({sum(y_t == y_p for y_t, y_p in zip(y_true, y_pred))}/480)")
    print(f"MACRO PRECISION:  {p_macro * 100:.2f}%")
    print(f"MACRO RECALL:     {r_macro * 100:.2f}%")
    print(f"MACRO F1-SCORE:   {f1_macro * 100:.2f}%")
    print(f"WEIGHTED F1:      {f1_weighted * 100:.2f}%")
    print("=" * 70)
    print("\nCLASSIFICATION REPORT:")
    print(clf_report)
    print("\nCONFUSION MATRIX:")
    print(cm)

    # 6. Save Artifacts in production_evaluation directory
    print(f"\nSaving evaluation artifacts to {EVAL_DIR}...")

    # A. production_predictions.csv
    csv_path = EVAL_DIR / "production_predictions.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "image_filename", "true_class", "predicted_class", "confidence", "confidence_percent", "correct", "yolo_detected"
        ])
        writer.writeheader()
        writer.writerows(predictions_records)
    print(f"  [SAVED] {csv_path.name}")

    # B. production_classification_report.txt
    txt_path = EVAL_DIR / "production_classification_report.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("FUSION SCALP PRODUCTION MODEL EVALUATION REPORT\n")
        f.write("Model Checkpoint: models/best_full_roi_fusion.pth\n")
        f.write(f"Checkpoint SHA256: {sha256_hash}\n")
        f.write(f"Evaluated Test Samples: {len(test_rows)} images (120 per class)\n")
        f.write(f"Overall Accuracy: {acc * 100:.4f}%\n")
        f.write(f"Macro Precision: {p_macro * 100:.4f}%\n")
        f.write(f"Macro Recall: {r_macro * 100:.4f}%\n")
        f.write(f"Macro F1-Score: {f1_macro * 100:.4f}%\n")
        f.write(f"Weighted F1-Score: {f1_weighted * 100:.4f}%\n\n")
        f.write("CLASSIFICATION REPORT:\n")
        f.write(clf_report)
        f.write("\n\nCONFUSION MATRIX (Labels: " + ", ".join(ml_model.CLASSES) + "):\n")
        f.write(str(cm))
        f.write("\n")
    print(f"  [SAVED] {txt_path.name}")

    # C. production_confusion_matrix.png
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(ml_model.CLASSES)),
        yticks=np.arange(len(ml_model.CLASSES)),
        xticklabels=ml_model.CLASSES,
        yticklabels=ml_model.CLASSES,
        title="Production FullImageROIFusion - Confusion Matrix (480 Test Images)",
        ylabel="True Label",
        xlabel="Predicted Label"
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=14, fontweight="bold"
            )
    fig.tight_layout()
    png_path = EVAL_DIR / "production_confusion_matrix.png"
    plt.savefig(png_path, dpi=300)
    plt.close()
    print(f"  [SAVED] {png_path.name}")

    # D. production_test_results.json
    per_class_summary = {}
    for idx, c_name in enumerate(ml_model.CLASSES):
        per_class_summary[c_name] = {
            "precision": round(float(p_per_class[idx]), 6),
            "recall": round(float(r_per_class[idx]), 6),
            "f1_score": round(float(f1_per_class[idx]), 6),
            "support": int(support_per_class[idx])
        }

    results_summary = {
        "checkpoint_filename": active_ckpt_path.name,
        "checkpoint_sha256": sha256_hash,
        "architecture": "FullImageROIFusion (Dual ConvNeXt-V2 Tiny)",
        "num_classes": 4,
        "classes": ml_model.CLASSES,
        "total_test_samples": len(test_rows),
        "overall_accuracy": round(acc * 100, 4),
        "macro_precision": round(p_macro * 100, 4),
        "macro_recall": round(r_macro * 100, 4),
        "macro_f1": round(f1_macro * 100, 4),
        "weighted_f1": round(f1_weighted * 100, 4),
        "per_class_metrics": per_class_summary,
        "confusion_matrix": cm.tolist(),
        "confused_classes_count": int(np.sum(cm) - np.trace(cm))
    }
    json_path = EVAL_DIR / "production_test_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results_summary, f, indent=4)
    print(f"  [SAVED] {json_path.name}")

    print("\nEvaluation successfully completed and all artifacts generated!")

if __name__ == "__main__":
    main()

