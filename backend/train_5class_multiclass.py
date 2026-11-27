import os
os.environ["YOLO_AUTOINSTALL"] = "False"
import sys
import csv
import json
import time
import hashlib
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from PIL import Image
from torchvision import transforms
from ultralytics import YOLO
import timm
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)

# ============================================================
# SEED CONFIGURATION
# ============================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cpu")

# ============================================================
# PATHS
# ============================================================
BACKEND_DIR = Path(__file__).resolve().parent
MODELS_DIR = BACKEND_DIR / "models"
HEALTHY_DIR = Path(r"C:\Users\akash\Downloads\Fusion-Scalp(modified) (2)\Fusion-Scalp(modified)\healthy")
MANIFEST_HEALTHY = BACKEND_DIR / "healthy_split_manifest.csv"

PUBLICATION_MANIFESTS = Path(r"C:\Users\akash\Downloads\fusion-scalp (1)\dth fusions\dth fusions\Fusion-scalp\backend\dth\publication_pipeline\manifests")
TRAIN_MANIFEST_PATH = PUBLICATION_MANIFESTS / "train_manifest.csv"
VAL_MANIFEST_PATH = PUBLICATION_MANIFESTS / "val_manifest.csv"
TEST_MANIFEST_PATH = PUBLICATION_MANIFESTS / "test_manifest.csv"

ORIGINAL_CHECKPOINT_PATH = MODELS_DIR / "best_full_roi_fusion.pth"
EXP_PREV_CHECKPOINT_PATH = MODELS_DIR / "best_full_roi_fusion_with_normal.pth"
NEW_CHECKPOINT_PATH = MODELS_DIR / "best_full_roi_fusion_5class_multiclass.pth"
YOLO_MODEL_PATH = MODELS_DIR / "best.pt"

EVAL_5CLASS_DIR = BACKEND_DIR / "five_class_evaluation"
CACHE_DIR = BACKEND_DIR / "feature_cache"

EVAL_5CLASS_DIR.mkdir(exist_ok=True, parents=True)
CACHE_DIR.mkdir(exist_ok=True, parents=True)

# ============================================================
# 5-CLASS MAPPING
# ============================================================
CLASSES = [
    "Alopecia Areata",      # 0
    "Contact Dermatitis",   # 1
    "Folliculitis",         # 2
    "Lichen Planus",        # 3
    "Normal Scalp"          # 4
]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

# ============================================================
# ARCHITECTURE DEFINITION: FullImageROIFusion
# ============================================================
class FullImageROIFusion(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.full_model = timm.create_model("convnextv2_tiny.fcmae_ft_in22k_in1k", num_classes=0)
        self.roi_model = timm.create_model("convnextv2_tiny.fcmae_ft_in22k_in1k", num_classes=0)
        self.classifier = nn.Sequential(
            nn.Linear(self.full_model.num_features + self.roi_model.num_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, full_image, roi_image):
        full_features = self.full_model(full_image)
        roi_features = self.roi_model(roi_image)
        fused = torch.cat([full_features, roi_features], dim=1)
        return self.classifier(fused)

# ============================================================
# TRANSFORMS & YOLO ROI
# ============================================================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def create_yolo_roi(yolo_model, image):
    results = yolo_model.predict(
        source=image,
        conf=0.10,
        device="cpu",
        verbose=False
    )
    result = results[0]
    if result.boxes is None or len(result.boxes) == 0:
        return image, False, None

    boxes = result.boxes.xyxy.cpu().numpy()
    width, height = image.size
    x_min = boxes[:, 0].min()
    y_min = boxes[:, 1].min()
    x_max = boxes[:, 2].max()
    y_max = boxes[:, 3].max()

    box_width = x_max - x_min
    box_height = y_max - y_min
    padding_x = box_width * 0.10
    padding_y = box_height * 0.10

    x_min = max(0, int(x_min - padding_x))
    y_min = max(0, int(y_min - padding_y))
    x_max = min(width, int(x_max + padding_x))
    y_max = min(height, int(y_max + padding_y))

    roi = image.crop((x_min, y_min, x_max, y_max))
    bbox = {"x_min": x_min, "y_min": y_min, "x_max": x_max, "y_max": y_max}
    return roi, True, bbox

def compute_sha256(filepath):
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest().upper()

# ============================================================
# FEATURE EXTRACTION & CACHING
# ============================================================
def extract_dataset_features(base_model, yolo_model, records, split_name, cache_file):
    if cache_file.exists():
        print(f"Loading cached {split_name} features from {cache_file.name}...")
        data = torch.load(cache_file)
        return data["features"], data["labels"], data["records"]

    print(f"Extracting 1536-d features for {split_name} ({len(records)} images)...")
    features_list = []
    labels_list = []
    t_start = time.time()

    with torch.no_grad():
        for idx, rec in enumerate(records, 1):
            img_path = Path(rec["file_path"])
            label_idx = rec["label_idx"]

            img = Image.open(img_path).convert("RGB")
            roi, detected, bbox = create_yolo_roi(yolo_model, img)

            f_tensor = transform(img).unsqueeze(0).to(DEVICE)
            r_tensor = transform(roi).unsqueeze(0).to(DEVICE)

            full_feat = base_model.full_model(f_tensor)
            roi_feat = base_model.roi_model(r_tensor)
            fused_1536 = torch.cat([full_feat, roi_feat], dim=1) # [1, 1536]

            features_list.append(fused_1536.squeeze(0).cpu())
            labels_list.append(label_idx)

            if idx % 100 == 0 or idx == len(records):
                elapsed = time.time() - t_start
                rate = idx / elapsed if elapsed > 0 else 0
                eta = (len(records) - idx) / rate if rate > 0 else 0
                print(f"  [{split_name}] Extracted {idx}/{len(records)} ({rate:.1f} img/s, ETA: {eta:.0f}s)")

    features_tensor = torch.stack(features_list)
    labels_tensor = torch.tensor(labels_list, dtype=torch.long)

    print(f"Saving {split_name} features cache to {cache_file.name} ({features_tensor.shape})...")
    torch.save({"features": features_tensor, "labels": labels_tensor, "records": records}, cache_file)
    return features_tensor, labels_tensor, records

# ============================================================
# MAIN PIPELINE
# ============================================================
def main():
    print("=" * 80)
    print("FUSION SCALP: 5-CLASS MULTICLASS TRAINING (DISEASE + NORMAL SCALP)")
    print("=" * 80)

    # 1. Checkpoint Preservation Checks
    print("\n--- PHASE 5 PRE-CHECK: CHECKPOINT SAFETY ---")
    orig_sha256 = compute_sha256(ORIGINAL_CHECKPOINT_PATH)
    expected_orig_sha256 = "5EA3F7C05CB10233EC4128817DD9267446D0BE993E65F3E601B96333DEE2088F"
    print(f"Original Checkpoint: {ORIGINAL_CHECKPOINT_PATH.name}")
    print(f"Original SHA256:     {orig_sha256}")
    assert orig_sha256 == expected_orig_sha256, f"Original checkpoint SHA256 mismatch! {orig_sha256}"
    print("[PASS] Original production checkpoint verified intact.")

    assert EXP_PREV_CHECKPOINT_PATH.exists(), "Previous experimental checkpoint missing!"
    print(f"[PASS] Previous experimental checkpoint preserved: {EXP_PREV_CHECKPOINT_PATH.name}")
    print(f"New Checkpoint will be saved to: {NEW_CHECKPOINT_PATH.name}")

    # 2. Data Preparation (Phase 1)
    print("\n--- PHASE 1: DATA PREPARATION & MANIFEST PARSING ---")
    # Load Healthy Manifest
    with open(MANIFEST_HEALTHY, "r", encoding="utf-8") as f:
        healthy_rows = list(csv.DictReader(f))
    train_healthy = [
        {"file_path": str(HEALTHY_DIR / r["relative_path"]), "disease": "Normal Scalp", "label_idx": 4, "split": "train"}
        for r in healthy_rows if r["split"] == "train"
    ]
    val_healthy = [
        {"file_path": str(HEALTHY_DIR / r["relative_path"]), "disease": "Normal Scalp", "label_idx": 4, "split": "valid"}
        for r in healthy_rows if r["split"] == "valid"
    ]
    test_healthy = [
        {"file_path": str(HEALTHY_DIR / r["relative_path"]), "disease": "Normal Scalp", "label_idx": 4, "split": "test"}
        for r in healthy_rows if r["split"] == "test"
    ]

    # Load Disease Manifests
    with open(TRAIN_MANIFEST_PATH, "r", encoding="utf-8") as f:
        train_disease_rows = list(csv.DictReader(f))
    train_disease = [
        {"file_path": r["file_path"], "disease": r["disease"], "label_idx": CLASS_TO_IDX[r["disease"]], "split": "train"}
        for r in train_disease_rows
    ]

    with open(VAL_MANIFEST_PATH, "r", encoding="utf-8") as f:
        val_disease_rows = list(csv.DictReader(f))
    val_disease = [
        {"file_path": r["file_path"], "disease": r["disease"], "label_idx": CLASS_TO_IDX[r["disease"]], "split": "valid"}
        for r in val_disease_rows
    ]

    with open(TEST_MANIFEST_PATH, "r", encoding="utf-8") as f:
        test_disease_rows = list(csv.DictReader(f))
    test_disease = [
        {"file_path": r["file_path"], "disease": r["disease"], "label_idx": CLASS_TO_IDX[r["disease"]], "split": "test"}
        for r in test_disease_rows
    ]

    # Combine splits
    combined_train = train_disease + train_healthy
    combined_val = val_disease + val_healthy
    combined_test = test_disease + test_healthy

    # Verify all files exist
    assert all(Path(r["file_path"]).exists() for r in combined_train), "Missing training images!"
    assert all(Path(r["file_path"]).exists() for r in combined_val), "Missing validation images!"
    assert all(Path(r["file_path"]).exists() for r in combined_test), "Missing test images!"

    # Split breakdown
    def print_split_summary(name, dataset):
        counts = {c: 0 for c in CLASSES}
        for r in dataset:
            counts[r["disease"]] += 1
        print(f"\n{name} Split (Total {len(dataset)} images):")
        for idx, c in enumerate(CLASSES):
            print(f"  [{idx}] {c:20s}: {counts[c]:4d} images ({counts[c]/len(dataset)*100:.1f}%)")
        return counts

    train_counts = print_split_summary("COMBINED TRAINING", combined_train)
    val_counts = print_split_summary("COMBINED VALIDATION", combined_val)
    test_counts = print_split_summary("COMBINED INDEPENDENT TEST", combined_test)

    assert len(combined_train) == 3488, f"Expected 3488 train samples, got {len(combined_train)}"
    assert len(combined_val) == 987, f"Expected 987 val samples, got {len(combined_val)}"
    assert len(combined_test) == 507, f"Expected 507 test samples, got {len(combined_test)}"

    # Class Weights for Imbalanced Training (addressing 840 vs 128)
    n_samples = len(combined_train)
    n_classes = len(CLASSES)
    class_weights = []
    for c in CLASSES:
        count = train_counts[c]
        weight = n_samples / (n_classes * count)
        class_weights.append(weight)
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)
    print(f"\nComputed balanced class weights for CrossEntropyLoss:")
    for idx, (c, w) in enumerate(zip(CLASSES, class_weights)):
        print(f"  [{idx}] {c:20s}: weight = {w:.4f}")

    # 3. Model Loading & Feature Extraction (Phase 2 Prep)
    print("\n--- PHASE 2: MODEL INITIALIZATION & FEATURE EXTRACTION ---")
    print("Loading base FullImageROIFusion from original checkpoint...")
    base_model = FullImageROIFusion(num_classes=4)
    orig_state_dict = torch.load(ORIGINAL_CHECKPOINT_PATH, map_location=DEVICE)
    base_model.load_state_dict(orig_state_dict)
    base_model.eval()

    print("Loading YOLO11n model...")
    yolo_model = YOLO(str(YOLO_MODEL_PATH))

    # Extract or load cached features
    train_cache = CACHE_DIR / "train_features_3488.pt"
    val_cache = CACHE_DIR / "val_features_987.pt"

    train_feats, train_labels, _ = extract_dataset_features(base_model, yolo_model, combined_train, "TRAIN", train_cache)
    val_feats, val_labels, _ = extract_dataset_features(base_model, yolo_model, combined_val, "VAL", val_cache)

    # 4. Classifier Architecture & Pretrained Weight Transfer
    print("\nSetting up 5-Class Classifier Head...")
    # Classifier architecture: Linear(1536, 256) -> ReLU -> Dropout(0.3) -> Linear(256, 5)
    classifier_5class = nn.Sequential(
        nn.Linear(1536, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, 5)
    ).to(DEVICE)

    # Copy pretrained Linear(1536, 256) weights and biases
    with torch.no_grad():
        classifier_5class[0].weight.copy_(orig_state_dict["classifier.0.weight"])
        classifier_5class[0].bias.copy_(orig_state_dict["classifier.0.bias"])

        # For Linear(256, 5): copy rows 0..3 from original classifier.3
        orig_w4 = orig_state_dict["classifier.3.weight"] # [4, 256]
        orig_b4 = orig_state_dict["classifier.3.bias"]   # [4]
        classifier_5class[3].weight[:4, :].copy_(orig_w4)
        classifier_5class[3].bias[:4].copy_(orig_b4)

        # Initialize row 4 (Normal Scalp)
        # Use Xavier/normal initialization scaled to match the average L2 norm of the 4 disease weight rows
        target_norm = orig_w4.norm(dim=1).mean().item()
        w4_init = torch.randn(1, 256)
        w4_init = (w4_init / w4_init.norm(dim=1, keepdim=True)) * target_norm
        classifier_5class[3].weight[4:5, :].copy_(w4_init)
        # Initialize bias to mean of existing biases
        classifier_5class[3].bias[4] = orig_b4.mean().item()

    print(f"Classifier head initialized.")
    print(f"  Rows 0-3 initialized from original checkpoint.")
    print(f"  Row 4 initialized with matching norm {target_norm:.4f} and bias {orig_b4.mean().item():.4f}.")

    # 5. Training Loop with Sensible Learning Rates & Early Stopping
    print("\n--- PHASE 2 TRAINING: 5-CLASS MULTICLASS OBJECTIVE ---")
    BATCH_SIZE = 32
    EPOCHS = 40
    PATIENCE = 10

    # Sensible fine-tuning learning rates:
    # Fusion layer Linear(1536, 256): 1e-4
    # Classification layer Linear(256, 5): 1e-3
    optimizer = torch.optim.AdamW([
        {"params": classifier_5class[0].parameters(), "lr": 1e-4, "weight_decay": 1e-4},
        {"params": classifier_5class[3].parameters(), "lr": 1e-3, "weight_decay": 1e-4}
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

    train_dataset = TensorDataset(train_feats, train_labels)
    # Balanced shuffle
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    best_val_macro_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = -1
    best_classifier_state = None
    best_val_metrics = None
    epochs_no_improve = 0
    training_history = []

    print(f"Training for up to {EPOCHS} epochs (Batch Size: {BATCH_SIZE}, LR fusion: 1e-4, LR classifier: 1e-3)...")

    for epoch in range(1, EPOCHS + 1):
        classifier_5class.train()
        total_loss = 0.0
        correct_train = 0
        total_train = 0

        for b_feats, b_labels in train_loader:
            b_feats, b_labels = b_feats.to(DEVICE), b_labels.to(DEVICE)
            optimizer.zero_grad()
            logits = classifier_5class(b_feats)
            loss = criterion(logits, b_labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(b_labels)
            preds = logits.argmax(dim=1)
            correct_train += (preds == b_labels).sum().item()
            total_train += len(b_labels)

        scheduler.step()
        train_loss = total_loss / total_train
        train_acc = correct_train / total_train

        # Validation (Phase 3 on 987 samples)
        classifier_5class.eval()
        with torch.no_grad():
            val_logits = classifier_5class(val_feats)
            val_loss = criterion(val_logits, val_labels).item()
            val_preds = val_logits.argmax(dim=1).numpy()
            y_val_true = val_labels.numpy()

        val_acc = accuracy_score(y_val_true, val_preds)
        p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
            y_val_true, val_preds, average="macro", zero_division=0
        )
        p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
            y_val_true, val_preds, average="weighted", zero_division=0
        )
        cm_val = confusion_matrix(y_val_true, val_preds, labels=list(range(5)))

        # Per-class metrics
        p_cls, r_cls, f1_cls, _ = precision_recall_fscore_support(
            y_val_true, val_preds, labels=list(range(5)), zero_division=0
        )

        # Disease-to-Normal false positives: classes 0..3 predicted as 4
        disease_to_normal_fp = int(sum(cm_val[i, 4] for i in range(4)))
        # Normal-to-Disease false negatives: class 4 predicted as 0..3
        normal_to_disease_fn = int(sum(cm_val[4, j] for j in range(4)))

        epoch_record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc * 100, 2),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc * 100, 2),
            "macro_f1": round(f1_macro * 100, 2),
            "weighted_f1": round(f1_weighted * 100, 2),
            "normal_recall": round(r_cls[4] * 100, 2),
            "normal_precision": round(p_cls[4] * 100, 2),
            "disease_to_normal_fp": disease_to_normal_fp,
            "normal_to_disease_fn": normal_to_disease_fn,
        }
        training_history.append(epoch_record)

        # Check early stopping / best model selection based on Macro F1
        improved = False
        if f1_macro > best_val_macro_f1:
            best_val_macro_f1 = f1_macro
            best_val_loss = val_loss
            best_epoch = epoch
            best_classifier_state = {k: v.cpu().clone() for k, v in classifier_5class.state_dict().items()}
            best_val_metrics = {
                "epoch": epoch,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "macro_precision": p_macro,
                "macro_recall": r_macro,
                "macro_f1": f1_macro,
                "weighted_f1": f1_weighted,
                "per_class": {
                    CLASSES[i]: {
                        "precision": p_cls[i],
                        "recall": r_cls[i],
                        "f1": f1_cls[i],
                        "support": int((y_val_true == i).sum())
                    }
                    for i in range(5)
                },
                "confusion_matrix": cm_val.tolist(),
                "disease_to_normal_fp": disease_to_normal_fp,
                "normal_to_disease_fn": normal_to_disease_fn
            }
            epochs_no_improve = 0
            improved = True
        else:
            epochs_no_improve += 1

        flag = " [BEST]" if improved else ""
        print(f"Epoch [{epoch:02d}/{EPOCHS:02d}] "
              f"TrLoss: {train_loss:.4f} TrAcc: {train_acc*100:.1f}% | "
              f"ValLoss: {val_loss:.4f} ValAcc: {val_acc*100:.2f}% | "
              f"MacroF1: {f1_macro*100:.2f}% | "
              f"Normal R: {r_cls[4]*100:.1f}% P: {p_cls[4]*100:.1f}% | "
              f"D->N FP: {disease_to_normal_fp} N->D FN: {normal_to_disease_fn}{flag}")

        if epochs_no_improve >= PATIENCE:
            print(f"\nEarly stopping triggered after {epoch} epochs (no improvement for {PATIENCE} epochs).")
            break

    # 6. Save Full 5-Class Model Checkpoint
    print(f"\n--- SAVING BEST 5-CLASS MODEL CHECKPOINT (Epoch {best_epoch}) ---")
    full_5class_model = FullImageROIFusion(num_classes=5)
    # Load feature extractor weights from original model
    full_5class_model.full_model.load_state_dict(base_model.full_model.state_dict())
    full_5class_model.roi_model.load_state_dict(base_model.roi_model.state_dict())
    # Load trained classifier weights
    full_5class_model.classifier.load_state_dict(best_classifier_state)

    torch.save(full_5class_model.state_dict(), NEW_CHECKPOINT_PATH)
    new_ckpt_sha256 = compute_sha256(NEW_CHECKPOINT_PATH)
    print(f"Saved new 5-class checkpoint to: {NEW_CHECKPOINT_PATH.name}")
    print(f"New Checkpoint Size:   {NEW_CHECKPOINT_PATH.stat().st_size} bytes")
    print(f"New Checkpoint SHA256: {new_ckpt_sha256}")

    # 7. Phase 3 Validation Summary
    print("\n" + "=" * 80)
    print(f"PHASE 3: BEST VALIDATION RESULTS (Epoch {best_epoch} on 987 Samples)")
    print("=" * 80)
    print(f"Validation Accuracy: {best_val_metrics['val_acc'] * 100:.2f}%")
    print(f"Macro Precision:     {best_val_metrics['macro_precision'] * 100:.2f}%")
    print(f"Macro Recall:        {best_val_metrics['macro_recall'] * 100:.2f}%")
    print(f"Macro F1-Score:      {best_val_metrics['macro_f1'] * 100:.2f}%")
    print(f"Weighted F1-Score:   {best_val_metrics['weighted_f1'] * 100:.2f}%")
    print(f"Disease->Normal FP:  {best_val_metrics['disease_to_normal_fp']} / 960")
    print(f"Normal->Disease FN:  {best_val_metrics['normal_to_disease_fn']} / 27")
    print("\nValidation Confusion Matrix:")
    print(np.array(best_val_metrics["confusion_matrix"]))

    # 8. Phase 4: Final Evaluation on Combined Independent Test Set (507 Samples)
    print("\n" + "=" * 80)
    print("PHASE 4: FINAL INDEPENDENT TEST EVALUATION (507 SAMPLES)")
    print("=" * 80)
    print("Loading saved 5-class checkpoint from disk for end-to-end evaluation...")
    eval_model = FullImageROIFusion(num_classes=5)
    eval_model.load_state_dict(torch.load(NEW_CHECKPOINT_PATH, map_location=DEVICE))
    eval_model.eval()

    test_predictions_records = []
    y_test_true = []
    y_test_pred = []
    test_confidences = []

    t_eval_start = time.time()
    with torch.no_grad():
        for idx, rec in enumerate(combined_test, 1):
            img_path = Path(rec["file_path"])
            true_disease = rec["disease"]
            true_idx = rec["label_idx"]

            img = Image.open(img_path).convert("RGB")
            roi, detected, bbox = create_yolo_roi(yolo_model, img)

            f_tensor = transform(img).unsqueeze(0).to(DEVICE)
            r_tensor = transform(roi).unsqueeze(0).to(DEVICE)

            logits = eval_model(f_tensor, r_tensor)
            probs = torch.softmax(logits, dim=1)[0].numpy()
            pred_idx = int(np.argmax(probs))
            pred_disease = CLASSES[pred_idx]
            conf = float(probs[pred_idx])

            y_test_true.append(true_idx)
            y_test_pred.append(pred_idx)
            test_confidences.append(conf)

            test_predictions_records.append({
                "image_filename": img_path.name,
                "true_class": true_disease,
                "predicted_class": pred_disease,
                "confidence": round(conf, 6),
                "confidence_percent": round(conf * 100, 2),
                "correct": (pred_idx == true_idx),
                "yolo_detected": detected
            })

            if idx % 100 == 0 or idx == len(combined_test):
                print(f"  Evaluated {idx}/{len(combined_test)} test images...")

    # Test Metrics
    test_acc = accuracy_score(y_test_true, y_test_pred)
    p_test_cls, r_test_cls, f1_test_cls, sup_test_cls = precision_recall_fscore_support(
        y_test_true, y_test_pred, labels=list(range(5)), zero_division=0
    )
    p_test_macro, r_test_macro, f1_test_macro, _ = precision_recall_fscore_support(
        y_test_true, y_test_pred, average="macro", zero_division=0
    )
    p_test_weighted, r_test_weighted, f1_test_weighted, _ = precision_recall_fscore_support(
        y_test_true, y_test_pred, average="weighted", zero_division=0
    )
    cm_test = confusion_matrix(y_test_true, y_test_pred, labels=list(range(5)))
    clf_test_report = classification_report(y_test_true, y_test_pred, target_names=CLASSES, digits=4)

    test_disease_to_normal_fp = int(sum(cm_test[i, 4] for i in range(4)))
    test_normal_to_disease_fn = int(sum(cm_test[4, j] for j in range(4)))

    print("\n" + "=" * 80)
    print(f"FINAL INDEPENDENT TEST RESULTS (507 Images)")
    print("=" * 80)
    print(f"OVERALL ACCURACY: {test_acc * 100:.2f}% ({sum(yt == yp for yt, yp in zip(y_test_true, y_test_pred))}/507)")
    print(f"MACRO PRECISION:  {p_test_macro * 100:.2f}%")
    print(f"MACRO RECALL:     {r_test_macro * 100:.2f}%")
    print(f"MACRO F1-SCORE:   {f1_test_macro * 100:.2f}%")
    print(f"WEIGHTED F1:      {f1_test_weighted * 100:.2f}%")
    print(f"Disease->Normal FP: {test_disease_to_normal_fp} / 480")
    print(f"Normal->Disease FN: {test_normal_to_disease_fn} / 27")
    print("\nCLASSIFICATION REPORT:")
    print(clf_test_report)
    print("\nCONFUSION MATRIX:")
    print(cm_test)

    # 9. Save Artifacts to five_class_evaluation
    print(f"\nSaving evaluation artifacts to {EVAL_5CLASS_DIR}...")

    # CSV
    csv_path = EVAL_5CLASS_DIR / "five_class_predictions.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "image_filename", "true_class", "predicted_class", "confidence", "confidence_percent", "correct", "yolo_detected"
        ])
        writer.writeheader()
        writer.writerows(test_predictions_records)
    print(f"  [SAVED] {csv_path.name}")

    # Classification Report TXT
    txt_path = EVAL_5CLASS_DIR / "five_class_classification_report.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("FUSION SCALP 5-CLASS MULTICLASS EVALUATION REPORT\n")
        f.write("===================================================\n")
        f.write(f"Model Checkpoint: {NEW_CHECKPOINT_PATH.name}\n")
        f.write(f"Checkpoint SHA256: {new_ckpt_sha256}\n")
        f.write(f"Total Test Samples: 507 (480 Disease + 27 Normal Scalp)\n")
        f.write(f"Best Validation Epoch: {best_epoch}\n\n")
        f.write(f"Overall Accuracy:  {test_acc * 100:.4f}%\n")
        f.write(f"Macro Precision:   {p_test_macro * 100:.4f}%\n")
        f.write(f"Macro Recall:      {r_test_macro * 100:.4f}%\n")
        f.write(f"Macro F1-Score:    {f1_test_macro * 100:.4f}%\n")
        f.write(f"Weighted F1-Score: {f1_test_weighted * 100:.4f}%\n")
        f.write(f"Disease->Normal FP: {test_disease_to_normal_fp} / 480\n")
        f.write(f"Normal->Disease FN: {test_normal_to_disease_fn} / 27\n\n")
        f.write("CLASSIFICATION REPORT:\n")
        f.write(clf_test_report)
        f.write("\n\nCONFUSION MATRIX (Labels: " + ", ".join(CLASSES) + "):\n")
        f.write(str(cm_test))
        f.write("\n")
    print(f"  [SAVED] {txt_path.name}")

    # Confusion Matrix PNG
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm_test, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(CLASSES)),
        yticks=np.arange(len(CLASSES)),
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        title="5-Class FullImageROIFusion - Confusion Matrix (507 Test Images)",
        ylabel="True Label",
        xlabel="Predicted Label"
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")

    thresh = cm_test.max() / 2.0
    for i in range(cm_test.shape[0]):
        for j in range(cm_test.shape[1]):
            ax.text(
                j, i, format(cm_test[i, j], "d"),
                ha="center", va="center",
                color="white" if cm_test[i, j] > thresh else "black",
                fontsize=13, fontweight="bold"
            )
    fig.tight_layout()
    png_path = EVAL_5CLASS_DIR / "five_class_confusion_matrix.png"
    plt.savefig(png_path, dpi=300)
    plt.close()
    print(f"  [SAVED] {png_path.name}")

    # Test Results JSON
    per_class_summary = {}
    for idx, c_name in enumerate(CLASSES):
        per_class_summary[c_name] = {
            "precision": round(float(p_test_cls[idx]), 6),
            "recall": round(float(r_test_cls[idx]), 6),
            "f1_score": round(float(f1_test_cls[idx]), 6),
            "support": int(sup_test_cls[idx])
        }

    results_summary = {
        "checkpoint_filename": NEW_CHECKPOINT_PATH.name,
        "checkpoint_sha256": new_ckpt_sha256,
        "base_checkpoint_sha256": orig_sha256,
        "architecture": "FullImageROIFusion (Dual ConvNeXt-V2 Tiny)",
        "num_classes": 5,
        "classes": CLASSES,
        "train_samples": len(combined_train),
        "val_samples": len(combined_val),
        "test_samples": len(combined_test),
        "best_epoch": best_epoch,
        "best_val_metrics": best_val_metrics,
        "test_overall_accuracy": round(test_acc * 100, 4),
        "test_macro_precision": round(p_test_macro * 100, 4),
        "test_macro_recall": round(r_test_macro * 100, 4),
        "test_macro_f1": round(f1_test_macro * 100, 4),
        "test_weighted_f1": round(f1_test_weighted * 100, 4),
        "test_disease_to_normal_fp": test_disease_to_normal_fp,
        "test_normal_to_disease_fn": test_normal_to_disease_fn,
        "per_class_metrics": per_class_summary,
        "confusion_matrix": cm_test.tolist(),
        "training_history": training_history
    }
    json_path = EVAL_5CLASS_DIR / "five_class_test_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results_summary, f, indent=4)
    print(f"  [SAVED] {json_path.name}")

    # 10. Post-Training Preservation Verification (Phase 5)
    print("\n--- PHASE 5 POST-CHECK: SYSTEM & CHECKPOINT INTEGRITY ---")
    final_orig_sha256 = compute_sha256(ORIGINAL_CHECKPOINT_PATH)
    assert final_orig_sha256 == expected_orig_sha256, "Original checkpoint was corrupted!"
    print(f"[VERIFIED] Original 4-class checkpoint SHA256 preserved: {final_orig_sha256}")

    assert EXP_PREV_CHECKPOINT_PATH.exists(), "Previous experimental checkpoint missing!"
    print(f"[VERIFIED] Previous experimental checkpoint preserved: {EXP_PREV_CHECKPOINT_PATH.name}")

    # Verify ml_model.py still points to original 4-class model
    import ml_model
    assert len(ml_model.CLASSES) == 4, "ml_model.CLASSES modified!"
    assert ml_model.convnext_model.classifier[3].out_features == 4, "ml_model classifier modified!"
    print("[VERIFIED] ml_model.py still active in 4-class production mode.")

    print("\n" + "=" * 80)
    print("EXPERIMENT COMPLETED SUCCESSFULLY!")
    print("=" * 80)

if __name__ == "__main__":
    main()

