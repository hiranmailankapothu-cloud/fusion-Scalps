import numpy as np
import torch
import timm
import torch.nn as nn
import joblib

from PIL import Image
from torchvision import transforms
from ultralytics import YOLO
import json
from pathlib import Path

# Base models
BASE_DIR = Path(__file__).resolve().parent

YOLO_MODEL_PATH = (
    BASE_DIR / "models" / "best.pt"
)

# Full Image + ROI model (Grad-CAM & Prediction)
CONVNEXT_MODEL_PATH = (
    BASE_DIR / "models" / "best_full_roi_fusion_5class_multiclass.pth"
)

# Expanded Full Image + ROI model with Normal Scalp
EXPANDED_CONVNEXT_MODEL_PATH = (
    BASE_DIR / "models" / "best_full_roi_fusion_with_normal.pth"
)

CLASS_CONFIG_PATH = (
    BASE_DIR / "models" / "class_config.json"
)

# Quantitative fusion model
# Used for final disease prediction
QUANT_MODEL_PATH = (
    BASE_DIR / "models" / "best_fusion_quantitative.pth"
)

# StandardScaler used during quantitative-model training
QUANT_SCALER_PATH = (
    BASE_DIR / "models" / "quantitative_scaler.pkl"
)


# ============================================================
# SETTINGS
# ============================================================

DEVICE = torch.device("cpu")

CLASSES = [
    "Alopecia Areata",
    "Contact Dermatitis",
    "Folliculitis",
    "Lichen Planus",
    "Normal Scalp"
]

YOLO_CONFIDENCE = 0.10


# ============================================================
# OLD FULL IMAGE + ROI MODEL
# USED ONLY FOR GRAD-CAM
# ============================================================

class FullImageROIFusion(nn.Module):

    def __init__(self, num_classes=5):

        super().__init__()

        self.full_model = timm.create_model(
            "convnextv2_tiny.fcmae_ft_in22k_in1k",
            num_classes=0
        )

        self.roi_model = timm.create_model(
            "convnextv2_tiny.fcmae_ft_in22k_in1k",
            num_classes=0
        )

        self.classifier = nn.Sequential(
            nn.Linear(
                self.full_model.num_features
                + self.roi_model.num_features,
                256
            ),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(
                256,
                num_classes
            )
        )

    def forward(
        self,
        full_image,
        roi_image
    ):

        full_features = self.full_model(
            full_image
        )

        roi_features = self.roi_model(
            roi_image
        )

        fused_features = torch.cat(
            [
                full_features,
                roi_features
            ],
            dim=1
        )

        return self.classifier(
            fused_features
        )


# ============================================================
# QUANTITATIVE FUSION MODEL
# USED FOR FINAL DISEASE PREDICTION
# ============================================================

class ConvNeXtQuantitativeFusion(nn.Module):

    def __init__(
        self,
        num_classes=4,
        num_quant_features=15
    ):

        super().__init__()

        self.backbone = timm.create_model(
            "convnextv2_tiny.fcmae_ft_in22k_in1k",
            num_classes=0
        )

        # Backbone was frozen during training
        for param in self.backbone.parameters():
            param.requires_grad = False

        visual_dim = self.backbone.num_features

        self.quant_branch = nn.Sequential(
            nn.Linear(
                num_quant_features,
                64
            ),
            nn.ReLU(),
            nn.Dropout(0.30),

            nn.Linear(
                64,
                64
            ),
            nn.ReLU(),
            nn.Dropout(0.30)
        )

        self.classifier = nn.Sequential(
            nn.Linear(
                visual_dim + 64,
                256
            ),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(
                256,
                num_classes
            )
        )

    def forward(
        self,
        image,
        quantitative_features
    ):

        visual_features = self.backbone(
            image
        )

        quant_features = self.quant_branch(
            quantitative_features
        )

        fused_features = torch.cat(
            [
                visual_features,
                quant_features
            ],
            dim=1
        )

        return self.classifier(
            fused_features
        )


# ============================================================
# LOAD OLD FULL + ROI MODEL
# USED FOR GRAD-CAM
# ============================================================

print("Loading production FullImageROIFusion model (5-class checkpoint)...")

# Default production model: 5-class checkpoint
convnext_model = FullImageROIFusion(
    num_classes=5
)

checkpoint = torch.load(
    CONVNEXT_MODEL_PATH,
    map_location=DEVICE
)

convnext_model.load_state_dict(
    checkpoint
)

convnext_model.to(DEVICE)

convnext_model.eval()

print(f"Production model loaded from: {CONVNEXT_MODEL_PATH.name} ({len(CLASSES)} classes)")


# ============================================================
# LOAD QUANTITATIVE FUSION MODEL
# USED FOR PREDICTION
# ============================================================

print("Loading quantitative fusion model...")

quant_model = ConvNeXtQuantitativeFusion(
    num_classes=4,
    num_quant_features=15
)

quant_checkpoint = torch.load(
    QUANT_MODEL_PATH,
    map_location=DEVICE
)

quant_model.load_state_dict(
    quant_checkpoint
)

quant_model.to(DEVICE)

quant_model.eval()

print("Quantitative fusion model loaded.")


# ============================================================
# LOAD QUANTITATIVE SCALER
# ============================================================

quant_scaler = joblib.load(
    QUANT_SCALER_PATH
)

print("Quantitative scaler loaded.")


# ============================================================
# LOAD YOLO
# ============================================================

print("Loading YOLO model...")

yolo_model = YOLO(
    str(YOLO_MODEL_PATH)
)

print("YOLO model loaded.")


# ============================================================
# IMAGE TRANSFORM
# ============================================================

transform = transforms.Compose([
    transforms.Resize(
        (224, 224)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[
            0.485,
            0.456,
            0.406
        ],
        std=[
            0.229,
            0.224,
            0.225
        ]
    )
])


# ============================================================
# CREATE YOLO ROI
# ============================================================

def create_yolo_roi(image):

    results = yolo_model.predict(
        source=image,
        conf=YOLO_CONFIDENCE,
        device="cpu",
        verbose=False
    )

    result = results[0]

    if (
        result.boxes is None
        or len(result.boxes) == 0
    ):

        return image, False, None

    boxes = (
        result.boxes.xyxy
        .cpu()
        .numpy()
    )

    width, height = image.size

    x_min = boxes[:, 0].min()
    y_min = boxes[:, 1].min()

    x_max = boxes[:, 2].max()
    y_max = boxes[:, 3].max()

    box_width = x_max - x_min
    box_height = y_max - y_min

    padding_x = box_width * 0.10
    padding_y = box_height * 0.10

    x_min = max(
        0,
        int(x_min - padding_x)
    )

    y_min = max(
        0,
        int(y_min - padding_y)
    )

    x_max = min(
        width,
        int(x_max + padding_x)
    )

    y_max = min(
        height,
        int(y_max + padding_y)
    )

    roi = image.crop(
        (
            x_min,
            y_min,
            x_max,
            y_max
        )
    )

    bbox = {
        "x_min": x_min,
        "y_min": y_min,
        "x_max": x_max,
        "y_max": y_max
    }

    return roi, True, bbox


# ============================================================
# EXTRACT 15 QUANTITATIVE FEATURES
# ============================================================

def extract_quantitative_features(image):

    results = yolo_model.predict(
        source=image,
        conf=YOLO_CONFIDENCE,
        device="cpu",
        verbose=False
    )

    result = results[0]

    if (
        result.boxes is None
        or len(result.boxes) == 0
    ):

        return None, False

    # Normalized YOLO coordinates:
    # x_center, y_center, width, height

    boxes = (
        result.boxes.xywhn
        .cpu()
        .numpy()
    )

    widths = boxes[:, 2].astype(
        float
    )

    heights = boxes[:, 3].astype(
        float
    )

    x_centers = boxes[:, 0].astype(
        float
    )

    y_centers = boxes[:, 1].astype(
        float
    )

    # Normalized box areas
    areas = widths * heights

    # Aspect ratios
    aspect_ratios = (
        widths
        / np.maximum(
            heights,
            1e-8
        )
    )

    # Spatial spread
    center_spread_x = np.std(
        x_centers
    )

    center_spread_y = np.std(
        y_centers
    )

    # EXACT 15 FEATURES USED DURING TRAINING

    features = np.array([
        len(boxes),

        np.sum(areas),
        np.mean(areas),
        np.max(areas),
        np.min(areas),
        np.std(areas),

        np.mean(widths),
        np.max(widths),

        np.mean(heights),
        np.max(heights),

        np.mean(aspect_ratios),

        np.mean(x_centers),
        np.mean(y_centers),

        center_spread_x,
        center_spread_y

    ], dtype=np.float32)

    return features, True


# ============================================================
# FINAL DISEASE PREDICTION
# QUANTITATIVE FUSION MODEL
# ============================================================

def predict_image(image_path):

    image = Image.open(
        image_path
    ).convert("RGB")

    # Create YOLO ROI
    roi, detected, bbox = create_yolo_roi(
        image
    )

    # Prepare full image
    full_tensor = transform(
        image
    ).unsqueeze(0).to(DEVICE)

    # Prepare ROI
    roi_tensor = transform(
        roi
    ).unsqueeze(0).to(DEVICE)

    # Final disease prediction
    # Uses the Full Image + ROI model
    with torch.no_grad():

        outputs = convnext_model(
            full_tensor,
            roi_tensor
        )

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        confidence, predicted = torch.max(
            probabilities,
            dim=1
        )

    predicted_index = predicted.item()

    confidence_value = confidence.item()

    disease = CLASSES[
        predicted_index
    ]

    probabilities_dict = {}

    for index, class_name in enumerate(
        CLASSES
    ):

        probabilities_dict[
            class_name
        ] = round(
            probabilities[0][index].item(),
            6
        )

    return {

        "disease": disease,

        "confidence": round(
            confidence_value,
            6
        ),

        "confidence_percent": round(
            confidence_value * 100,
            2
        ),

        "yolo_detected": detected,

        "roi_bbox": bbox,

        "probabilities": probabilities_dict
    }

# ============================================================
# GRAD-CAM
# OLD FULL + ROI MODEL
# ============================================================

def generate_gradcam(image_path):

    image = Image.open(
        image_path
    ).convert("RGB")

    # Create YOLO ROI
    roi, detected, bbox = (
        create_yolo_roi(
            image
        )
    )

    # Prepare images
    full_tensor = transform(
        image
    ).unsqueeze(0).to(DEVICE)

    roi_tensor = transform(
        roi
    ).unsqueeze(0).to(DEVICE)

    activations = []
    gradients = []

    # IMPORTANT:
    # Use the old ROI branch for the
    # previous Grad-CAM visualization

    target_layer = (
        convnext_model
        .roi_model
        .stages[-1]
        .blocks[-1]
    )

    def forward_hook(
        module,
        input,
        output
    ):

        activations.append(
            output
        )

    def backward_hook(
        module,
        grad_input,
        grad_output
    ):

        gradients.append(
            grad_output[0]
        )

    forward_handle = (
        target_layer.register_forward_hook(
            forward_hook
        )
    )

    backward_handle = (
        target_layer.register_full_backward_hook(
            backward_hook
        )
    )

    # Forward pass
    convnext_model.zero_grad()

    output = convnext_model(
        full_tensor,
        roi_tensor
    )

    predicted_class = (
        output.argmax(
            dim=1
        )
    )

    # Backward pass
    score = output[
        0,
        predicted_class.item()
    ]

    score.backward()

    # Remove hooks
    forward_handle.remove()
    backward_handle.remove()

    if len(activations) == 0:

        raise RuntimeError(
            "Grad-CAM activation was not captured."
        )

    if len(gradients) == 0:

        raise RuntimeError(
            "Grad-CAM gradient was not captured."
        )

    activation = activations[0]
    gradient = gradients[0]

    # ConvNeXt may output [B,H,W,C]
    if activation.dim() == 4:

        if (
            activation.shape[1]
            != gradient.shape[1]
        ):

            activation = (
                activation.permute(
                    0,
                    3,
                    1,
                    2
                )
            )

            gradient = (
                gradient.permute(
                    0,
                    3,
                    1,
                    2
                )
            )

    # Gradient weights
    weights = gradient.mean(
        dim=(2, 3),
        keepdim=True
    )

    # Grad-CAM
    cam = (
        weights * activation
    ).sum(
        dim=1
    )

    cam = torch.relu(
        cam
    )

    cam = (
        cam
        .squeeze()
        .detach()
        .cpu()
        .numpy()
    )

    # Normalize
    cam -= cam.min()

    if cam.max() > 0:

        cam /= cam.max()

    return {

        "predicted_class": CLASSES[
            predicted_class.item()
        ],

        "heatmap": cam,

        "roi_bbox": bbox,

        "yolo_detected": detected
    }


# ============================================================
# SAVE GRAD-CAM IMAGE
# ROI-BASED VISUALIZATION
# ============================================================

def save_gradcam_image(
    image_path,
    output_path
):

    image = Image.open(
        image_path
    ).convert("RGB")

    result = generate_gradcam(
        image_path
    )

    heatmap = result[
        "heatmap"
    ]

    # If YOLO did not detect anything,
    # use the complete image
    if result["roi_bbox"] is None:

        roi = image

        x_min = 0
        y_min = 0

        x_max = image.width
        y_max = image.height

    else:

        x_min = result[
            "roi_bbox"
        ]["x_min"]

        y_min = result[
            "roi_bbox"
        ]["y_min"]

        x_max = result[
            "roi_bbox"
        ]["x_max"]

        y_max = result[
            "roi_bbox"
        ]["y_max"]

        roi = image.crop(
            (
                x_min,
                y_min,
                x_max,
                y_max
            )
        )

    # Resize heatmap to ROI
    heatmap_image = Image.fromarray(
        (
            heatmap * 255
        ).astype(
            np.uint8
        )
    )

    heatmap_image = (
        heatmap_image.resize(
            roi.size,
            Image.Resampling.BILINEAR
        )
    )

    heatmap_array = (
        np.array(
            heatmap_image
        ).astype(
            np.float32
        ) / 255.0
    )

    # Blue → green → red heatmap
    red = (
        heatmap_array * 255
    )

    green = (
        1
        - np.abs(
            heatmap_array - 0.5
        ) * 2
    ) * 255

    blue = (
        1 - heatmap_array
    ) * 255

    heatmap_rgb = np.stack(
        [
            red,
            green,
            blue
        ],
        axis=2
    ).astype(
        np.uint8
    )

    heatmap_color = (
        Image.fromarray(
            heatmap_rgb
        ).convert(
            "RGB"
        )
    )

    # Blend with ROI
    overlay = Image.blend(
        roi,
        heatmap_color,
        alpha=0.45
    )

    # Put ROI visualization back
    # into the original image
    result_image = image.copy()

    result_image.paste(
        overlay,
        (
            x_min,
            y_min
        )
    )

    result_image.save(
        output_path
    )

    return result_image