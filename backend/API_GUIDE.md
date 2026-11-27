# Fusion Scalp Backend

## Backend address
http://127.0.0.1:8000

## Upload an image
POST /api/images/upload

Upload an image. The backend returns an `image_id`.

## Get image details
GET /api/images/{image_id}

Use the `image_id` returned after uploading.

## Create a demo prediction
POST /api/predict/{image_id}

This currently returns placeholder data. It is not a real scalp assessment.

## View prediction history
GET /api/predictions/{image_id}

Returns saved prediction records for that image.

## Important
The backend must be running for the frontend to call these endpoints.