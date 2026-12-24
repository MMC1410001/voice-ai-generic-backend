# # Requires: pip install google-auth
# from google.oauth2 import service_account
# import google.auth.transport.requests
# import datetime

# SERVICE_ACCOUNT_FILE = "serviceAccountKey_python.json"  # your service account JSON
# SCOPES = ["https://www.googleapis.com/auth/cloud-platform"]  # adjust as required

# creds = service_account.Credentials.from_service_account_file(
#     SERVICE_ACCOUNT_FILE, scopes=SCOPES
# )

# request = google.auth.transport.requests.Request()
# creds.refresh(request)  # obtains an access token (valid ~1 hour)

# print("access_token:", creds.token)
# print("expiry UTC:", creds.expiry.isoformat())




# pip install firebase-admin
# import firebase_admin
# from firebase_admin import credentials, auth

# cred = credentials.Certificate("serviceAccountKey_python.json")
# firebase_admin.initialize_app(cred)

# user_email = "user@example.com"

# # Generate a custom token
# custom_token = auth.create_custom_token(user_email)

# print("Custom token:", custom_token.decode("utf-8"))




import firebase_admin
from firebase_admin import credentials, auth
import requests

# Step 1: Initialize Firebase Admin SDK
cred = credentials.Certificate("serviceAccountKey_python.json")
firebase_admin.initialize_app(cred)

# Step 2: Create custom token for the user
user_email = "user@example.com"
custom_token = auth.create_custom_token(user_email).decode("utf-8")
print("✅ Custom token created.")

# Step 3: Exchange custom token for ID token using Firebase Identity Toolkit REST API
FIREBASE_API_KEY = "REDACTED"  # ⬅️ Get this from Firebase Console > Project Settings > General > Web API Key

url = f"https://identitytoolkit.googleapis.com/v1/accounts:signInWithCustomToken?key={FIREBASE_API_KEY}"
payload = {
    "token": custom_token,
    "returnSecureToken": True
}

response = requests.post(url, json=payload)
if response.status_code == 200:
    id_token = response.json()["idToken"]
    print("✅ ID token generated successfully.")
    print("ID Token:", id_token)
else:
    print("❌ Failed to exchange token:", response.text)
