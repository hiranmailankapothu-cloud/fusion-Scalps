

import getpass
from uuid import uuid4
from datetime import datetime, timezone

from pymongo import MongoClient
from passlib.context import CryptContext

# Connect to MongoDB
client = MongoClient("mongodb://localhost:27017")
db = client["fusion_scalp"]
users_collection = db["users"]

# Use the same password hashing scheme as the backend
pwd_context = CryptContext(
    schemes=["bcrypt"],
    deprecated="auto"
)

print("\n===== CREATE ADMIN ACCOUNT =====")

name = input("Enter admin name: ").strip()
email = input("Enter admin email: ").strip().lower()
password = getpass.getpass("Enter admin password: ")
confirm_password = getpass.getpass("Confirm admin password: ")

if not name or not email:
    raise ValueError("Name and email cannot be empty.")

if len(password) < 12:
    raise ValueError("Password must contain at least 12 characters.")

if password != confirm_password:
    raise ValueError("Passwords do not match.")

# Prevent duplicate accounts
existing_user = users_collection.find_one({"email": email})

if existing_user:
    raise ValueError("An account with this email already exists.")

# Create admin record
admin_record = {
    "user_id": str(uuid4()),
    "name": name,
    "email": email,
    "password_hash": pwd_context.hash(password),
    "role": "admin",
    "status": "active",
    "created_at": datetime.now(timezone.utc)
}

users_collection.insert_one(admin_record)

print("\nAdmin account created successfully!")
print("Email:", email)
print("Role: admin")
print("Status: active")

client.close()
