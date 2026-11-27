from pathlib import Path
from PIL import Image
from ml_model import yolo_model

image_path = Path(r"C:\Users\jdivy\Downloads\conimage.jpg")

image = Image.open(image_path).convert("RGB")

for conf in [0.25, 0.10, 0.05, 0.01]:

    results = yolo_model.predict(
        source=image,
        conf=conf,
        imgsz=416,
        device="cpu",
        verbose=False
    )

    boxes = results[0].boxes

    print("\n-----------------------------")
    print("Confidence threshold:", conf)
    print("Number of detections:", len(boxes))

    if len(boxes) > 0:
        for i in range(len(boxes)):
            cls = int(boxes.cls[i].item())
            score = float(boxes.conf[i].item())

            print(
                "Detection:",
                i + 1,
                "| Class:",
                cls,
                "| Confidence:",
                round(score, 4)
            )