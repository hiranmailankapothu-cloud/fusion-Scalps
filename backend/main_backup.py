import os
from dotenv import load_dotenv
from pathlib import Path
import httpx

# Load environment variables FIRST
ENV_FILE = Path(__file__).resolve().parent / ".env"
load_dotenv(ENV_FILE)

print(
    "OpenRouter API Key Loaded:",
    bool(os.getenv("OPENROUTER_API_KEY"))
)

from uuid import uuid4
from datetime import datetime, timezone
from io import BytesIO

from ml_model import (
    predict_image as run_ml_prediction,
    save_gradcam_image
)

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException,
    Depends,
)

from rag.rag_engine import retrieve_information
from rag.llm_engine import generate_explanation
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.responses import FileResponse

from pymongo import MongoClient
from pymongo.errors import PyMongoError

from passlib.context import CryptContext
from jose import jwt

from pydantic import BaseModel, EmailStr, Field

from PIL import Image, UnidentifiedImageError

# ============================================================
# GOOGLE PLACES API CONFIGURATION
# ============================================================

ENV_FILE = Path(__file__).resolve().parent / ".env"


GOOGLE_PLACES_API_KEY = os.getenv("GOOGLE_PLACES_API_KEY")

print(
    "Google Places API Key Loaded:",
    bool(GOOGLE_PLACES_API_KEY)
)

# ============================================================
# FASTAPI APP
# ============================================================

app = FastAPI(
    title="Fusion Scalp Backend",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json"
)


# ============================================================
# PASSWORD HASHING
# ============================================================

pwd_context = CryptContext(
    schemes=["bcrypt"],
    deprecated="auto"
)


# ============================================================
# JWT SETTINGS
# ============================================================

SECRET_KEY = "fusion-scalp-secret-key-change-later"
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60


security = HTTPBearer()


# ============================================================
# MONGODB CONNECTION
# ============================================================

client = MongoClient(
    "mongodb://localhost:27017",
    serverSelectionTimeoutMS=3000
)

db = client["fusion_scalp"]


# ============================================================
# COLLECTIONS
# ============================================================

users_collection = db["users"]
images_collection = db["images"]
predictions_collection = db["predictions"]
history_collection = db["history"]


# ============================================================
# AUTHENTICATION
# ============================================================

def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security)
):
    token = credentials.credentials

    try:
        payload = jwt.decode(
            token,
            SECRET_KEY,
            algorithms=[ALGORITHM]
        )

        user_id = payload.get("user_id")
        email = payload.get("email")

        if user_id is None or email is None:
            raise HTTPException(
                status_code=401,
                detail="Invalid authentication token."
            )

        return {
            "user_id": user_id,
            "email": email
        }

    except Exception:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired authentication token."
        )


# ============================================================
# REQUEST MODELS
# ============================================================

class RegisterRequest(BaseModel):
    name: str
    email: EmailStr
    password: str


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class NearbyHospitalsRequest(BaseModel):
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    radius: int = Field(default=5000, ge=500, le=50000)

class HistoryRequest(BaseModel):
    patient_name: str
    age: str
    gender: str

    previous_disease: str = ""
    symptoms: str = ""
    disease_details: str = ""

    image_id: str
    image_ids: list[str] = Field(default_factory=list)

    disease: str = ""
    


# ============================================================
# UPLOAD SETTINGS
# ============================================================

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)


ALLOWED_TYPES = {
    "image/jpeg",
    "image/png",
    "image/webp"
}


ALLOWED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp"
}


ALLOWED_IMAGE_FORMATS = {
    "JPEG",
    "PNG",
    "WEBP"
}


MAX_FILE_SIZE = 5 * 1024 * 1024


# ============================================================
# HOME
# ============================================================

@app.get("/")
def home():
    return {
        "message": "Fusion Scalp Backend is running!"
    }


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/api/health")
def health():
    return {
        "status": "healthy",
        "message": "Backend is working properly"
    }


# ============================================================
# NEARBY DERMATOLOGY HOSPITALS
# ============================================================

@app.post("/api/nearby-hospitals")
async def get_nearby_hospitals(
    request: NearbyHospitalsRequest,
    current_user: dict = Depends(get_current_user)
):
    if not GOOGLE_PLACES_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="Google Places API key is not configured."
        )

    url = "https://places.googleapis.com/v1/places:searchText"

    headers = {
        "Content-Type": "application/json",
        "X-Goog-Api-Key": GOOGLE_PLACES_API_KEY,
        "X-Goog-FieldMask": (
            "places.id,"
            "places.displayName,"
            "places.formattedAddress,"
            "places.location,"
            "places.rating,"
            "places.userRatingCount,"
            "places.googleMapsUri,"
            "places.websiteUri,"
            "places.nationalPhoneNumber"
        )
    }

    payload = {
        "textQuery": "dermatologist dermatology hospital skin clinic",
        "locationBias": {
            "circle": {
                "center": {
                    "latitude": request.latitude,
                    "longitude": request.longitude
                },
                "radius": float(request.radius)
            }
        },
        "maxResultCount": 20
    }

    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            response = await client.post(
                url,
                headers=headers,
                json=payload
            )

        if response.status_code != 200:
            print("Google Places API error:", response.text)

            raise HTTPException(
                status_code=502,
                detail="Google Places hospital search failed."
            )

        data = response.json()

        hospitals = []

        for place in data.get("places", []):
            hospitals.append({
                "place_id": place.get("id"),
                "name": place.get("displayName", {}).get("text"),
                "address": place.get("formattedAddress"),
                "latitude": place.get("location", {}).get("latitude"),
                "longitude": place.get("location", {}).get("longitude"),
                "rating": place.get("rating"),
                "total_ratings": place.get("userRatingCount"),
                "phone": place.get("nationalPhoneNumber"),
                "website": place.get("websiteUri"),
                "maps_url": place.get("googleMapsUri")
            })

        return {
            "message": "Nearby dermatology search completed.",
            "count": len(hospitals),
            "hospitals": hospitals
        }

    except httpx.RequestError:
        raise HTTPException(
            status_code=503,
            detail="Could not connect to Google Places API."
        )

# ============================================================
# DATABASE HEALTH CHECK
# ============================================================

@app.get("/api/db-health")
def database_health():

    try:

        client.admin.command("ping")

        return {
            "status": "connected",
            "database": "fusion_scalp"
        }

    except PyMongoError:

        return {
            "status": "error",
            "message": "Could not connect to MongoDB"
        }


# ============================================================
# IMAGE UPLOAD
# ============================================================

@app.post("/api/images/upload")
async def upload_image(
    file: UploadFile = File(...),
    current_user: dict = Depends(get_current_user)
):

    # --------------------------------------------------------
    # Check content type
    # --------------------------------------------------------

    if file.content_type not in ALLOWED_TYPES:

        raise HTTPException(
            status_code=400,
            detail="Please upload a JPG, PNG, or WebP image."
        )


    # --------------------------------------------------------
    # Check extension
    # --------------------------------------------------------

    extension = Path(
        file.filename or ""
    ).suffix.lower()


    if extension not in ALLOWED_EXTENSIONS:

        raise HTTPException(
            status_code=400,
            detail="Unsupported file extension."
        )


    # --------------------------------------------------------
    # Read file
    # --------------------------------------------------------

    image_bytes = await file.read()


    if not image_bytes:

        raise HTTPException(
            status_code=400,
            detail="The file is empty."
        )


    # --------------------------------------------------------
    # Check file size
    # --------------------------------------------------------

    if len(image_bytes) > MAX_FILE_SIZE:

        raise HTTPException(
            status_code=413,
            detail="Image must be 5 MB or smaller."
        )


    # --------------------------------------------------------
    # Validate actual image
    # --------------------------------------------------------

    try:

        with Image.open(BytesIO(image_bytes)) as image:
            image.verify()

        with Image.open(BytesIO(image_bytes)) as image:

            if image.format not in ALLOWED_IMAGE_FORMATS:

                raise HTTPException(
                    status_code=400,
                    detail="Please upload a valid JPG, PNG, or WebP image."
                )

    except (
        UnidentifiedImageError,
        OSError
    ):

        raise HTTPException(
            status_code=400,
            detail="The uploaded file is not a valid image."
        )


    # --------------------------------------------------------
    # Create unique image ID
    # --------------------------------------------------------

    image_id = str(uuid4())

    saved_filename = f"{image_id}{extension}"

    saved_path = UPLOAD_DIR / saved_filename


    # --------------------------------------------------------
    # Save image to uploads folder
    # --------------------------------------------------------

    saved_path.write_bytes(image_bytes)


    # --------------------------------------------------------
    # MongoDB image record
    # --------------------------------------------------------

    image_record = {

        "image_id": image_id,

        "user_id": current_user["user_id"],

        "original_filename": file.filename,

        "saved_filename": saved_filename,

        "content_type": file.content_type,

        "size_bytes": len(image_bytes),

        "uploaded_at": datetime.now(timezone.utc),

        "status": "uploaded"
    }


    # --------------------------------------------------------
    # Save metadata
    # --------------------------------------------------------

    try:

        images_collection.insert_one(
            image_record
        )

    except PyMongoError:

        if saved_path.exists():
            saved_path.unlink()

        raise HTTPException(
            status_code=503,
            detail="Database is currently unavailable. Please try again."
        )


    # --------------------------------------------------------
    # Response
    # --------------------------------------------------------

    return {

        "message": "Image uploaded successfully",

        "image_id": image_id,

        "filename": saved_filename
    }


# ============================================================
# PREDICTION
# ============================================================

@app.post("/api/predict/{image_id}")
def predict_image(
    image_id: str,
    current_user: dict = Depends(get_current_user)
):

    # --------------------------------------------------------
    # Check image ownership
    # --------------------------------------------------------

    image_record = images_collection.find_one(
        {
            "image_id": image_id,
            "user_id": current_user["user_id"]
        }
    )

    if image_record is None:
        raise HTTPException(
            status_code=404,
            detail="Image not found."
        )

    # --------------------------------------------------------
    # REAL ML PREDICTION
    # --------------------------------------------------------

    image_path = UPLOAD_DIR / image_record["saved_filename"]

    try:

        # Quantitative fusion model prediction
        result = run_ml_prediction(image_path)

        # ----------------------------------------------------
        # Generate Grad-CAM
        # ----------------------------------------------------

        gradcam_filename = f"{image_id}_gradcam.png"
        gradcam_path = UPLOAD_DIR / gradcam_filename

        save_gradcam_image(
            image_path,
            gradcam_path
        )

    except Exception as error:

        print(
            "ML prediction error:",
            error
        )

        raise HTTPException(
            status_code=500,
            detail="ML model prediction failed."
        )

    # --------------------------------------------------------
    # RAG + LLM
    # --------------------------------------------------------

    try:

        # Disease predicted by the quantitative fusion model
        predicted_disease = result["disease"]

        # Model confidence
        confidence = result["confidence"]

        # Retrieve disease-specific information
        retrieved_information = retrieve_information(
            predicted_disease,
            top_k=3
        )

        # Generate grounded explanation
        explanation = generate_explanation(
            predicted_disease,
            confidence,
            retrieved_information
        )
        print("\n==============================")
        print("RAG + LLM EXPLANATION")
        print("==============================")
        print(explanation)
        print("==============================\n")

    except Exception as error:

        print(
            "RAG + LLM error:",
            error
        )

        # We don't fail the complete prediction if the
        # explanation service is temporarily unavailable.
        explanation = (
            "AI-assisted explanation is currently unavailable. "
            "Please try again later."
        )

    # --------------------------------------------------------
    # Create prediction record
    # --------------------------------------------------------

    prediction = {

        "image_id": image_id,

        "user_id": current_user["user_id"],

        "result_type": "ml",

        "disease": result["disease"],

        "confidence": result["confidence"],

        "confidence_percent": result[
            "confidence_percent"
        ],

        "yolo_detected": result[
            "yolo_detected"
        ],

        "roi_bbox": result[
            "roi_bbox"
        ],

        "probabilities": result[
            "probabilities"
        ],

        "gradcam_filename": gradcam_filename,

        # RAG + LLM explanation
        "explanation": explanation,

        "created_at": datetime.now(
            timezone.utc
        )
    }

    # --------------------------------------------------------
    # Save prediction
    # --------------------------------------------------------

    try:

        predictions_collection.insert_one(
            prediction.copy()
        )

    except PyMongoError:

        raise HTTPException(
            status_code=503,
            detail="Could not save prediction."
        )

    # --------------------------------------------------------
    # Return prediction
    # --------------------------------------------------------

    return {

        "message": "ML prediction created successfully.",

        "prediction": {

            "image_id": prediction["image_id"],

            "user_id": prediction["user_id"],

            "result_type": prediction["result_type"],

            "disease": prediction["disease"],

            "confidence": prediction["confidence"],

            "confidence_percent": prediction[
                "confidence_percent"
            ],

            "yolo_detected": prediction[
                "yolo_detected"
            ],

            "roi_bbox": prediction[
                "roi_bbox"
            ],

            "probabilities": prediction[
                "probabilities"
            ],

            "gradcam_filename": gradcam_filename,

            # RAG + LLM explanation
            "explanation": prediction[
                "explanation"
            ]
        }
    }
# ============================================================
# GET PREDICTIONS
# ============================================================

@app.get("/api/predictions/{image_id}")
def get_predictions(
    image_id: str,
    current_user: dict = Depends(get_current_user)
):

    # --------------------------------------------------------
    # Check image ownership
    # --------------------------------------------------------

    image_record = images_collection.find_one(
        {
            "image_id": image_id,
            "user_id": current_user["user_id"]
        }
    )


    if image_record is None:

        raise HTTPException(
            status_code=404,
            detail="Image not found."
        )


    # --------------------------------------------------------
    # Get predictions
    # --------------------------------------------------------

    records = list(

        predictions_collection.find(

            {
                "image_id": image_id,
                "user_id": current_user["user_id"]
            },

            {
                "_id": 0
            }

        ).sort(
            "created_at",
            -1
        )
    )


    return {

        "image_id": image_id,

        "count": len(records),

        "predictions": records
    }


# ============================================================
# GET IMAGE
# ============================================================

@app.get("/api/images/{image_id}")
def get_image(
    image_id: str,
    current_user: dict = Depends(get_current_user)
):

    # --------------------------------------------------------
    # Find image
    # --------------------------------------------------------

    image_record = images_collection.find_one(
        {
            "image_id": image_id,
            "user_id": current_user["user_id"]
        }
    )


    if image_record is None:

        raise HTTPException(
            status_code=404,
            detail="Image not found."
        )


    # --------------------------------------------------------
    # Find image file
    # --------------------------------------------------------

    image_path = (
        UPLOAD_DIR /
        image_record["saved_filename"]
    )


    if not image_path.exists():

        raise HTTPException(
            status_code=404,
            detail="Image file not found."
        )


    # --------------------------------------------------------
    # Return actual image
    # --------------------------------------------------------

    return FileResponse(
        path=image_path,
        media_type=image_record.get(
            "content_type",
            "image/jpeg"
        ),
        filename=image_record.get(
            "original_filename",
            image_record["saved_filename"]
        )
    )

# ============================================================
# GET GRAD-CAM IMAGE
# ============================================================

@app.get("/api/gradcam/{image_id}")
def get_gradcam(
    image_id: str,
    current_user: dict = Depends(get_current_user)
):

    gradcam_path = UPLOAD_DIR / f"{image_id}_gradcam.png"

    if not gradcam_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Grad-CAM image not found."
        )

    return FileResponse(
        path=gradcam_path,
        media_type="image/png",
        filename=f"{image_id}_gradcam.png"
    )

    
# ============================================================
# SAVE PATIENT HISTORY
# ============================================================

@app.post("/api/history")
def create_history(
    history: HistoryRequest,
    current_user: dict = Depends(get_current_user)
):

    # --------------------------------------------------------
    # Check primary image ownership
    # --------------------------------------------------------

    image_record = images_collection.find_one(
        {
            "image_id": history.image_id,
            "user_id": current_user["user_id"]
        }
    )


    if image_record is None:

        raise HTTPException(
            status_code=404,
            detail="Image not found."
        )


    # --------------------------------------------------------
    # Check all additional images
    # --------------------------------------------------------

    image_ids = history.image_ids or [history.image_id]

    if history.image_id not in image_ids:
        image_ids.insert(0, history.image_id)


    for image_id in image_ids:

        image_exists = images_collection.find_one(
            {
                "image_id": image_id,
                "user_id": current_user["user_id"]
            }
        )

        if image_exists is None:

            raise HTTPException(
                status_code=404,
                detail=f"Image not found: {image_id}"
            )


    # --------------------------------------------------------
    # Create history record
    # --------------------------------------------------------

    history_record = {

        "history_id": str(uuid4()),

        "user_id": current_user["user_id"],

        "patient_name": history.patient_name,

        "age": history.age,

        "gender": history.gender,

        "previous_disease": history.previous_disease,

        "symptoms": history.symptoms,

        "disease_details": history.disease_details,

        "image_id": history.image_id,

        "image_ids": image_ids,

        "disease": history.disease,

        "created_at": datetime.now(timezone.utc)
    }


    # --------------------------------------------------------
    # Save / update history
    # --------------------------------------------------------

    try:

        result = history_collection.update_one(

            {
                "user_id": current_user["user_id"],
                "image_id": history.image_id
            },

            {
                "$set": history_record
            },

            upsert=True
        )

    except PyMongoError:

        raise HTTPException(
            status_code=503,
            detail="Could not save patient history."
        )


    # --------------------------------------------------------
    # Response
    # --------------------------------------------------------

    return {

        "message": "Patient history saved successfully.",

        "history_id": history_record["history_id"],

        "updated": result.matched_count > 0,

        "created": result.upserted_id is not None
    }


# ============================================================
# GET PATIENT HISTORY
# ============================================================

@app.get("/api/history")
def get_history(
    current_user: dict = Depends(get_current_user)
):

    try:

        records = list(

            history_collection.find(

                {
                    "user_id": current_user["user_id"]
                },

                {
                    "_id": 0
                }

            ).sort(
                [
                    ("patient_name", 1),
                    ("created_at", -1)
                ]
            )
        )

    except PyMongoError:

        raise HTTPException(
            status_code=503,
            detail="Could not retrieve patient history."
        )


    return {

        "count": len(records),

        "history": records
    }


# ============================================================
# REGISTER
# ============================================================

@app.post("/api/auth/register")
def register_user(
    user: RegisterRequest
):

    # --------------------------------------------------------
    # Check existing email
    # --------------------------------------------------------

    existing_user = users_collection.find_one(
        {
            "email": user.email
        }
    )


    if existing_user is not None:

        raise HTTPException(
            status_code=409,
            detail="An account with this email already exists."
        )


    # --------------------------------------------------------
    # Hash password
    # --------------------------------------------------------

    password_hash = pwd_context.hash(
        user.password
    )


    # --------------------------------------------------------
    # Create user ID
    # --------------------------------------------------------

    user_id = str(uuid4())


    # --------------------------------------------------------
    # User record
    # --------------------------------------------------------

    user_record = {

        "user_id": user_id,

        "name": user.name,

        "email": user.email,

        "password_hash": password_hash,

        "created_at": datetime.now(timezone.utc)
    }


    # --------------------------------------------------------
    # Save user
    # --------------------------------------------------------

    try:

        users_collection.insert_one(
            user_record
        )

    except PyMongoError:

        raise HTTPException(
            status_code=503,
            detail="Database is currently unavailable. Please try again."
        )


    # --------------------------------------------------------
    # Response
    # --------------------------------------------------------

    return {

        "message": "Registration successful",

        "user": {

            "user_id": user_id,

            "name": user.name,

            "email": user.email
        }
    }


# ============================================================
# LOGIN
# ============================================================

@app.post("/api/auth/login")
def login_user(
    user: LoginRequest
):

    # --------------------------------------------------------
    # Find user
    # --------------------------------------------------------

    existing_user = users_collection.find_one(
        {
            "email": user.email
        }
    )


    if existing_user is None:

        raise HTTPException(
            status_code=401,
            detail="Invalid email or password."
        )


    # --------------------------------------------------------
    # Verify password
    # --------------------------------------------------------

    if not pwd_context.verify(
        user.password,
        existing_user["password_hash"]
    ):

        raise HTTPException(
            status_code=401,
            detail="Invalid email or password."
        )


    # --------------------------------------------------------
    # JWT data
    # --------------------------------------------------------

    token_data = {

        "user_id": existing_user["user_id"],

        "email": existing_user["email"]
    }


    # --------------------------------------------------------
    # Create JWT
    # --------------------------------------------------------

    access_token = jwt.encode(
        token_data,
        SECRET_KEY,
        algorithm=ALGORITHM
    )


    # --------------------------------------------------------
    # Response
    # --------------------------------------------------------

    return {

        "message": "Login successful",

        "access_token": access_token,

        "token_type": "bearer",

        "user": {

            "user_id": existing_user["user_id"],

            "name": existing_user["name"],

            "email": existing_user["email"]
        }
    }


# ============================================================
# RUN SERVER
# ============================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000
    )