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
from fastapi.middleware.cors import CORSMiddleware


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
# CORS CONFIGURATION

FRONTEND_URL = os.getenv(
    "FRONTEND_URL",
    "http://localhost:5173"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        url.strip()
        for url in FRONTEND_URL.split(",")
        if url.strip()
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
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

SECRET_KEY = os.getenv("SECRET_KEY")

if not SECRET_KEY:
    raise RuntimeError("SECRET_KEY is missing from .env")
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
admin_audit_collection = db["admin_audit_logs"]
consents_collection = db["consents"]
doctor_notes_collection = db["doctor_notes"]
access_logs_collection = db["access_logs"]
activity_logs_collection = db["activity_logs"]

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

        # Fetch the latest user details from MongoDB
        current_user = users_collection.find_one(
            {"user_id": user_id}
        )

        if current_user is None:
            raise HTTPException(
                status_code=401,
                detail="User account not found."
            )

        # Existing accounts without a status are treated as active
        status = current_user.get("status", "active")

        if status != "active":
            raise HTTPException(
                status_code=403,
                detail="Your account is not active."
            )

        return {
            "user_id": current_user["user_id"],
            "email": current_user["email"],
            "name": current_user["name"],
            "role": current_user.get("role", "patient")
        }

    except HTTPException:
        raise

    except PyMongoError:
        raise HTTPException(
            status_code=503,
            detail="Could not verify user account."
        )

    except Exception:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired authentication token."
        )

# ============================================================
# ROLE-BASED ACCESS CONTROL
# ============================================================

def require_role(*allowed_roles):

    def role_checker(
        current_user: dict = Depends(get_current_user)
    ):

        user_role = current_user.get("role")

        if user_role not in allowed_roles:
            raise HTTPException(
                status_code=403,
                detail="You do not have permission to access this resource."
            )

        return current_user

    return role_checker


# ============================================================
# ROLE-SPECIFIC DEPENDENCIES
# ============================================================

require_patient = require_role("patient")

require_doctor = require_role("doctor")

require_admin = require_role("admin")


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


class DoctorRegisterRequest(BaseModel):
    name: str
    email: EmailStr
    password: str
    medical_registration_number: str
    qualification: str
    specialization: str
    hospital_or_clinic: str = ""


class DoctorVerificationRequest(BaseModel):
    decision: str
    reason: str = ""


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


class ConsentRequest(BaseModel):
    access_mode: str
    selected_doctor_ids: list[str] = Field(default_factory=list)


class DoctorNoteRequest(BaseModel):
    note: str = Field(min_length=1, max_length=3000)



# ============================================================
# CHECK WHETHER A DOCTOR CAN ACCESS A PATIENT
# ============================================================

def ensure_doctor_patient_access(patient_id: str, doctor_id: str):
    consent = consents_collection.find_one({
        "user_id": patient_id
    })

    if consent is None:
        raise HTTPException(
            status_code=403,
            detail="Patient has not granted access."
        )

    access_mode = consent.get("access_mode", "private")

    if access_mode == "all_verified":
        return consent

    if (
        access_mode == "selected"
        and doctor_id in consent.get("selected_doctor_ids", [])
    ):
        return consent

    raise HTTPException(
        status_code=403,
        detail="Patient has not granted access to your account."
    )


# ============================================================
# RECORD APPLICATION ACTIVITY
# ============================================================

def log_activity(user_id: str, role: str, action: str, details: str = ""):
    try:
        activity_logs_collection.insert_one({
            "user_id": user_id,
            "role": role,
            "action": action,
            "details": details,
            "timestamp": datetime.now(timezone.utc)
        })
    except PyMongoError:
        # Activity logging failure should not expose sensitive data.
        # The application operation can continue, but the failure
        # should be monitored and addressed.
        pass




# ============================================================
# ADMIN - VIEW RECENT ACTIVITY
# ============================================================

@app.get("/api/admin/activity")
def get_admin_activity(
    current_user: dict = Depends(require_admin)
):
    try:
        activities = list(activity_logs_collection.find(
            {},
            {"_id": 0}
        ).sort("timestamp", -1).limit(100))

        return {
            "count": len(activities),
            "activities": activities
        }

    except PyMongoError:
        raise HTTPException(
            status_code=503,
            detail="Could not retrieve activity logs."
        )



# ============================================================
# ADMIN - VIEW ADMIN AUDIT LOGS
# ============================================================

@app.get("/api/admin/audit-logs")
def get_admin_audit_logs(
    current_user: dict = Depends(require_admin)
):
    try:
        logs = list(admin_audit_collection.find(
            {},
            {"_id": 0}
        ).sort("timestamp", -1).limit(100))

        return {
            "count": len(logs),
            "audit_logs": logs
        }

    except PyMongoError:
        raise HTTPException(
            status_code=503,
            detail="Could not retrieve admin audit logs."
        )




# ============================================================
# PATIENT - VIEW WHO ACCESSED THEIR RECORDS
# ============================================================

@app.get("/api/patient/access-history")
def get_patient_access_history(
    current_user: dict = Depends(require_patient)
):
    try:
        logs = list(access_logs_collection.find(
            {"patient_id": current_user["user_id"]},
            {"_id": 0}
        ).sort("timestamp", -1).limit(100))

        return {
            "count": len(logs),
            "access_history": logs
        }

    except PyMongoError:
        raise HTTPException(
            status_code=503,
            detail="Could not retrieve access history."
        )


# ============================================================
# PATIENT - VIEW DOCTOR NOTES
# ============================================================

@app.get("/api/patient/doctor-notes")
def get_patient_doctor_notes(
    current_user: dict = Depends(require_patient)
):
    try:
        notes = list(doctor_notes_collection.find(
            {"patient_id": current_user["user_id"]},
            {"_id": 0}
        ).sort("created_at", -1))

        return {
            "count": len(notes),
            "notes": notes
        }

    except PyMongoError:
        raise HTTPException(
            status_code=503,
            detail="Could not retrieve doctor notes."
        )


# ============================================================
# ADMIN - DASHBOARD STATISTICS
# ============================================================

@app.get("/api/admin/dashboard/stats")
def get_admin_dashboard_stats(
    current_user: dict = Depends(require_admin)
):
    try:
        return {
            "total_users": users_collection.count_documents({}),
            "total_patients": users_collection.count_documents({
                "role": "patient"
            }),
            "total_doctors": users_collection.count_documents({
                "role": "doctor"
            }),
            "active_doctors": users_collection.count_documents({
                "role": "doctor",
                "status": "active"
            }),
            "pending_doctors": users_collection.count_documents({
                "role": "doctor",
                "status": "pending"
            }),
            "rejected_doctors": users_collection.count_documents({
                "role": "doctor",
                "status": "rejected"
            }),
            "total_images": images_collection.count_documents({}),
            "total_predictions": predictions_collection.count_documents({}),
            "total_history_records": history_collection.count_documents({})
        }

    except PyMongoError:
        raise HTTPException(
            status_code=503,
            detail="Could not retrieve dashboard statistics."
        )


# ============================================================
# DOCTOR - VIEW PATIENTS WHO SHARED RECORDS
# ============================================================

@app.get("/api/doctor/patients")
def get_doctor_patients(
    current_user: dict = Depends(require_doctor)
):
    doctor_id = current_user["user_id"]

    try:
        shared_consents = list(consents_collection.find({
            "$or": [
                {"access_mode": "all_verified"},
                {
                    "access_mode": "selected",
                    "selected_doctor_ids": doctor_id
                }
            ]
        }, {
            "_id": 0,
            "user_id": 1,
            "access_mode": 1
        }))

        patient_ids = [
            consent["user_id"]
            for consent in shared_consents
        ]

        patients = list(users_collection.find({
            "user_id": {"$in": patient_ids},
            "role": "patient",
            "status": "active"
        }, {
            "_id": 0,
            "user_id": 1,
            "name": 1
        }))

        return {
            "count": len(patients),
            "patients": patients
        }

    except PyMongoError:
        raise HTTPException(
            status_code=503,
            detail="Could not retrieve shared patients."
        )



# ============================================================
# DOCTOR - VIEW SHARED PATIENT RECORDS
# ============================================================

@app.get("/api/doctor/patients/{patient_id}/records")
def get_doctor_patient_records(
    patient_id: str,
    current_user: dict = Depends(require_doctor)
):
    doctor_id = current_user["user_id"]

    # Check consent on every request
    ensure_doctor_patient_access(patient_id, doctor_id)

    patient = users_collection.find_one({
        "user_id": patient_id,
        "role": "patient",
        "status": "active"
    }, {
        "_id": 0,
        "user_id": 1,
        "name": 1
    })

    if patient is None:
        raise HTTPException(
            status_code=404,
            detail="Patient not found."
        )

    try:
        # Record the doctor's access before returning patient data
        access_logs_collection.insert_one({
            "patient_id": patient_id,
            "actor_id": doctor_id,
            "actor_role": "doctor",
            "action": "doctor_viewed_patient_records",
            "timestamp": datetime.now(timezone.utc)
        })

        history = list(history_collection.find(
            {"user_id": patient_id},
            {"_id": 0, "user_id": 0}
        ))

        images = list(images_collection.find(
            {"user_id": patient_id},
            {"_id": 0, "user_id": 0, "saved_filename": 0}
        ))

        predictions = list(predictions_collection.find(
            {"user_id": patient_id},
            {"_id": 0, "user_id": 0}
        ))

        return {
            "patient": patient,
            "history": history,
            "images": images,
            "predictions": predictions
        }

    except PyMongoError:
        raise HTTPException(
            status_code=503,
            detail="Could not retrieve patient records."
        )




# ============================================================
# DOCTOR - ADD A NOTE FOR A PATIENT
# ============================================================

@app.post("/api/doctor/patients/{patient_id}/notes")
def add_doctor_note(
    patient_id: str,
    request: DoctorNoteRequest,
    current_user: dict = Depends(require_doctor)
):
    doctor_id = current_user["user_id"]

    ensure_doctor_patient_access(patient_id, doctor_id)

    patient = users_collection.find_one({
        "user_id": patient_id,
        "role": "patient",
        "status": "active"
    })

    if patient is None:
        raise HTTPException(
            status_code=404,
            detail="Patient not found."
        )

    note_record = {
        "note_id": str(uuid4()),
        "patient_id": patient_id,
        "doctor_id": doctor_id,
        "doctor_name": current_user["name"],
        "note": request.note.strip(),
        "created_at": datetime.now(timezone.utc)
    }

    try:
        doctor_notes_collection.insert_one(note_record)

        access_logs_collection.insert_one({
            "patient_id": patient_id,
            "actor_id": doctor_id,
            "actor_role": "doctor",
            "action": "doctor_added_note",
            "timestamp": datetime.now(timezone.utc)
        })

        note_record.pop("_id", None)

        return {
            "message": "Doctor note added successfully.",
            "note": note_record
        }

    except PyMongoError:
        raise HTTPException(
            status_code=503,
            detail="Could not save doctor note."
        )



# ============================================================
# DOCTOR - VIEW NOTES FOR A PATIENT
# ============================================================

@app.get("/api/doctor/patients/{patient_id}/notes")
def get_doctor_notes(
    patient_id: str,
    current_user: dict = Depends(require_doctor)
):
    doctor_id = current_user["user_id"]

    ensure_doctor_patient_access(patient_id, doctor_id)

    try:
        notes = list(doctor_notes_collection.find({
            "patient_id": patient_id,
            "doctor_id": doctor_id
        }, {
            "_id": 0
        }).sort("created_at", -1))

        return {
            "count": len(notes),
            "notes": notes
        }

    except PyMongoError:
        raise HTTPException(
            status_code=503,
            detail="Could not retrieve doctor notes."
        )



# ============================================================
# ADMIN - VIEW PENDING DOCTORS
# ============================================================

@app.get("/api/admin/doctors/pending")
def get_pending_doctors(
    current_user: dict = Depends(require_admin)
):
    try:
        pending_doctors = list(
            users_collection.find(
                {
                    "role": "doctor",
                    "status": "pending"
                },
                {
                    "_id": 0,
                    "password_hash": 0
                }
            )
        )

        return {
            "count": len(pending_doctors),
            "doctors": pending_doctors
        }

    except PyMongoError:
        raise HTTPException(
            status_code=503,
            detail="Could not retrieve pending doctor registrations."
        )


# ============================================================
# ADMIN - APPROVE OR REJECT DOCTORS
# ============================================================

@app.patch("/api/admin/doctors/{doctor_id}/verify")
def verify_doctor(
    doctor_id: str,
    request: DoctorVerificationRequest,
    current_user: dict = Depends(require_admin)
):

    decision = request.decision.strip().lower()

    # Validate decision
    if decision not in ["approved", "rejected"]:
        raise HTTPException(
            status_code=400,
            detail="Decision must be approved or rejected."
        )

    if decision == "rejected" and not request.reason.strip():
        raise HTTPException(
            status_code=400,
            detail="Please provide a reason for rejection."
        )

    # Find the doctor
    doctor = users_collection.find_one({
        "user_id": doctor_id,
        "role": "doctor"
    })

    if doctor is None:
        raise HTTPException(
            status_code=404,
            detail="Doctor not found."
        )

    # Only pending doctors can be verified
    if doctor.get("status") != "pending":
        raise HTTPException(
            status_code=409,
            detail="This doctor is not awaiting verification."
        )

    now = datetime.now(timezone.utc)

    if decision == "approved":

        update_data = {
            "status": "active",
            "verified_at": now,
            "verified_by": current_user["user_id"]
        }

    else:

        update_data = {
            "status": "rejected",
            "rejected_at": now,
            "rejected_by": current_user["user_id"],
            "rejection_reason": request.reason.strip()
        }
    try:
        result = users_collection.update_one(
            {
                "user_id": doctor_id,
                "role": "doctor",
                "status": "pending"
            },
            {
                "$set": update_data
            }
        )

        if result.modified_count != 1:
            raise HTTPException(
                status_code=409,
                detail="Doctor status changed. Refresh and try again."
            )

        admin_audit_collection.insert_one({
            "admin_id": current_user["user_id"],
            "action": f"doctor_{decision}",
            "target_doctor_id": doctor_id,
            "timestamp": now,
            "reason": request.reason.strip()
        })

    except HTTPException:
        raise

    except PyMongoError:
        raise HTTPException(
            status_code=503,
            detail="Database error while verifying doctor."
        )

    except PyMongoError:
        raise HTTPException(
            status_code=503,
            detail="Could not update doctor verification status."
        )

    return {
        "message": f"Doctor {decision} successfully.",
        "doctor_id": doctor_id,
        "status": "active" if decision == "approved" else "rejected"
    }



# ============================================================
# PATIENT - MANAGE RECORD SHARING CONSENT
# ============================================================

@app.put("/api/patient/consent")
def update_patient_consent(
    request: ConsentRequest,
    current_user: dict = Depends(require_patient)
):
    mode = request.access_mode.strip().lower()

    if mode not in ["private", "all_verified", "selected"]:
        raise HTTPException(
            status_code=400,
            detail="Invalid consent mode."
        )

    doctor_ids = list(set(request.selected_doctor_ids))

    if mode == "selected":
        if not doctor_ids:
            raise HTTPException(
                status_code=400,
                detail="Select at least one doctor."
            )

        verified_count = users_collection.count_documents({
            "user_id": {"$in": doctor_ids},
            "role": "doctor",
            "status": "active"
        })

        if verified_count != len(doctor_ids):
            raise HTTPException(
                status_code=400,
                detail="One or more selected doctors are not verified."
            )

    else:
        doctor_ids = []

    now = datetime.now(timezone.utc)

    consent_record = {
        "user_id": current_user["user_id"],
        "access_mode": mode,
        "selected_doctor_ids": doctor_ids,
        "updated_at": now
    }

    try:
        consents_collection.update_one(
            {"user_id": current_user["user_id"]},
            {"$set": consent_record},
            upsert=True
        )

        access_logs_collection.insert_one({
            "patient_id": current_user["user_id"],
            "actor_id": current_user["user_id"],
            "action": "consent_updated",
            "access_mode": mode,
            "timestamp": now
        })

    except PyMongoError:
        raise HTTPException(
            status_code=503,
            detail="Could not update consent."
        )

    return {
        "message": "Patient consent updated successfully.",
        "access_mode": mode,
        "selected_doctor_ids": doctor_ids
    }


# ============================================================
# PATIENT - VIEW CURRENT CONSENT
# ============================================================

@app.get("/api/patient/consent")
def get_patient_consent(
    current_user: dict = Depends(require_patient)
):
    consent = consents_collection.find_one(
        {"user_id": current_user["user_id"]},
        {"_id": 0}
    )

    if consent is None:
        return {
            "access_mode": "private",
            "selected_doctor_ids": []
        }

    return consent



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
    current_user: dict = Depends(require_patient)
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
    current_user: dict = Depends(require_patient)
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
    current_user: dict = Depends(require_patient)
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
    current_user: dict = Depends(require_patient)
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
    current_user: dict = Depends(require_patient)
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
    # Check Grad-CAM file
    # --------------------------------------------------------

    gradcam_path = UPLOAD_DIR / f"{image_id}_gradcam.png"

    if not gradcam_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Grad-CAM image not found."
        )

    # --------------------------------------------------------
    # Return Grad-CAM image
    # --------------------------------------------------------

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
    current_user: dict = Depends(require_patient)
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
    current_user: dict = Depends(require_patient)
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
    "role": "patient",
    "status": "active",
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
# DOCTOR REGISTRATION
# ============================================================

@app.post("/api/auth/doctor-register")
def register_doctor(
    doctor: DoctorRegisterRequest
):

    # --------------------------------------------------------
    # Check existing email
    # --------------------------------------------------------

    existing_user = users_collection.find_one({
        "email": doctor.email
    })

    if existing_user is not None:
        raise HTTPException(
            status_code=409,
            detail="An account with this email already exists."
        )

    # --------------------------------------------------------
    # Check medical registration number
    # --------------------------------------------------------

    existing_doctor = users_collection.find_one({
        "medical_registration_number":
            doctor.medical_registration_number
    })

    if existing_doctor is not None:
        raise HTTPException(
            status_code=409,
            detail="This medical registration number is already registered."
        )

    # --------------------------------------------------------
    # Hash password
    # --------------------------------------------------------

    password_hash = pwd_context.hash(
        doctor.password
    )

    # --------------------------------------------------------
    # Create doctor record
    # --------------------------------------------------------

    doctor_id = str(uuid4())

    doctor_record = {
        "user_id": doctor_id,
        "name": doctor.name,
        "email": doctor.email,
        "password_hash": password_hash,

        "role": "doctor",
        "status": "pending",

        "medical_registration_number":
            doctor.medical_registration_number,

        "qualification": doctor.qualification,
        "specialization": doctor.specialization,
        "hospital_or_clinic": doctor.hospital_or_clinic,

        "created_at": datetime.now(timezone.utc)
    }

    # --------------------------------------------------------
    # Save doctor
    # --------------------------------------------------------

    try:
        users_collection.insert_one(
            doctor_record
        )

    except PyMongoError:
        raise HTTPException(
            status_code=503,
            detail="Could not complete doctor registration."
        )

    # --------------------------------------------------------
    # Response
    # --------------------------------------------------------

    return {
        "message": "Doctor registration submitted successfully. Awaiting admin verification.",
        "doctor": {
            "user_id": doctor_id,
            "name": doctor.name,
            "email": doctor.email,
            "role": "doctor",
            "status": "pending"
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

        # Block inactive doctor accounts
    if existing_user.get("role") == "doctor":
        if existing_user.get("status") != "active":
            raise HTTPException(
                status_code=403,
                detail="Your doctor account is pending verification or has been rejected."
            )

    # --------------------------------------------------------
    # JWT data
    # --------------------------------------------------------

    token_data = {

    "user_id": existing_user["user_id"],

    "email": existing_user["email"],

    "role": existing_user.get("role", "patient")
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

    "email": existing_user["email"],

    "role": existing_user.get("role", "patient")
}
    }


# ============================================================
# RUN SERVER
# ============================================================
# ============================================================
# CREATE INITIAL ADMIN ACCOUNT
# ============================================================

def create_initial_admin():
    admin_email = "fusion@gmail.com"
    admin_password = "fusion@123"

    existing_admin = users_collection.find_one({
        "email": admin_email
    })

    if existing_admin is None:
        users_collection.insert_one({
            "user_id": str(uuid4()),
            "name": "Fusion Admin",
            "email": admin_email,
            "password_hash": pwd_context.hash(admin_password),
            "role": "admin",
            "status": "active",
            "created_at": datetime.now(timezone.utc)
        })
        print("Initial admin account created.")
    else:
        print("Admin account already exists.")
if __name__ == "__main__":

    create_initial_admin()

    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000
    )