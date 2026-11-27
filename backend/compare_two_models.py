import torch
from pathlib import Path
from PIL import Image

import ml_model


# ============================================================
# CHANGE THESE TWO IMAGE PATHS
# ============================================================

CONTACT_IMAGE = Path(r"C:\Users\jdivy\Downloads\conimage2.jpg")

# Put the actual path of your Lichen Planus image here
LICHEN_IMAGE = Path(r"C:\Users\jdivy\Downloads\lichen.jpeg")


# ============================================================
# CLASS NAMES
# ============================================================

CLASSES = [
    "Alopecia Areata",
    "Contact Dermatitis",
    "Folliculitis",
    "Lichen Planus"
]


# ============================================================
# OLD FULL IMAGE + ROI MODEL
# ============================================================

def predict_old_model(image_path):

    image = Image.open(image_path).convert("RGB")

    # Get YOLO ROI
    roi, detected, bbox = ml_model.create_yolo_roi(image)

    # Use the same preprocessing used by ml_model.py
    full_tensor = ml_model.transform(image).unsqueeze(0)
    roi_tensor = ml_model.transform(roi).unsqueeze(0)

    full_tensor = full_tensor.to(ml_model.DEVICE)
    roi_tensor = roi_tensor.to(ml_model.DEVICE)

    with torch.no_grad():

        logits = ml_model.convnext_model(
            full_tensor,
            roi_tensor
        )

        probabilities = torch.softmax(logits, dim=1)[0]

        predicted_index = int(torch.argmax(probabilities).item())

        confidence = float(
            probabilities[predicted_index].item()
        )

    return {
        "disease": CLASSES[predicted_index],
        "confidence": confidence * 100,
        "yolo_detected": detected,
        "bbox": bbox
    }


# ============================================================
# COMPARE ONE IMAGE
# ============================================================

def compare_image(image_path, true_class):

    print("\n")
    print("=" * 60)
    print("IMAGE:", image_path.name)
    print("TRUE DATASET CLASS:", true_class)
    print("=" * 60)

    # -----------------------------
    # OLD MODEL
    # -----------------------------

    try:

        old_result = predict_old_model(image_path)

        print("\nOLD FULL IMAGE + ROI MODEL")
        print("-----------------------------")
        print(
            "Prediction:",
            old_result["disease"]
        )
        print(
            "Confidence:",
            f"{old_result['confidence']:.2f}%"
        )
        print(
            "YOLO detected:",
            old_result["yolo_detected"]
        )
        print(
            "ROI:",
            old_result["bbox"]
        )

    except Exception as error:

        print("\nOLD MODEL ERROR:")
        print(error)


    # -----------------------------
    # QUANTITATIVE MODEL
    # -----------------------------

    try:

        quant_result = ml_model.predict_image(
            image_path
        )

        print("\nQUANTITATIVE FUSION MODEL")
        print("-----------------------------")
        print(
            "Prediction:",
            quant_result["disease"]
        )
        print(
            "Confidence:",
            f"{quant_result['confidence'] * 100:.2f}%"
        )
        print(
            "YOLO detected:",
            quant_result["yolo_detected"]
        )
        print(
            "ROI:",
            quant_result["roi_bbox"]
        )

    except Exception as error:

        print("\nQUANTITATIVE MODEL ERROR:")
        print(error)


# ============================================================
# RUN BOTH IMAGES
# ============================================================

compare_image(
    CONTACT_IMAGE,
    "Contact Dermatitis"
)

compare_image(
    LICHEN_IMAGE,
    "Lichen Planus"
)