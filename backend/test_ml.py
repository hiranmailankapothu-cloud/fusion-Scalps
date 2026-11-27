from ml_model import predict_image


image_path = r"C:\Users\jdivy\Downloads\aloimage.webp"


result = predict_image(image_path)


print()
print("=" * 50)
print("ML PREDICTION TEST")
print("=" * 50)

print("Disease:", result["disease"])
print("Confidence:", result["confidence_percent"], "%")
print("YOLO Detected:", result["yolo_detected"])
print("ROI:", result["roi_bbox"])

print()
print("Probabilities:")

for disease, probability in result["probabilities"].items():
    print(
        f"{disease}: {probability * 100:.2f}%"
    )

print("=" * 50)