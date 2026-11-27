from ml_model import save_gradcam_image

image_path = r"C:\Users\jdivy\Downloads\aloimage.webp"

output_path = "gradcam_saved.png"

save_gradcam_image(
    image_path,
    output_path
)

print("Grad-CAM image saved successfully!")
print("File:", output_path)