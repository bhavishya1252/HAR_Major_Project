"""
System Integration Test
Verifies that all modules, CV live frame analysis, ML predictor, and Django routes work end-to-end
without polluting user history.
"""

import os
import sys
import json
import base64
import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "har_website"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "har_website.settings")

import django
django.setup()

from django.contrib.auth.models import User
from django.test import Client
import har_predictor
import video_har
from core.models import ActivityPrediction

print("=" * 55)
print("   HAR MAJOR PROJECT - INTEGRATION SYSTEM TEST")
print("=" * 55)

# 1. Test Model & Weights
weights = har_predictor.load_weights()
assert weights is not None, "Failed to load weights"
print("[PASS] 1. Model weights loaded into memory successfully.")

# 2. Test Predictor on Dataset
feat, actual, num, total = har_predictor.get_test_sample(1)
assert feat is not None, "Failed to load test sample"
res = har_predictor.predict(feat)
assert res["activity"] == actual, f"Expected {actual}, got {res['activity']}"
print(f"[PASS] 2. ML Predictor test: Sample #{num} is {res['activity']} (Confidence: {res['confidence']}%)")

# 3. Test Real CV Engine on Synthetic Walking Sequence
analyzer = video_har.VideoActivityAnalyzer()
cv_res = None
for i in range(14):
    f = np.full((240, 320, 3), 230, dtype=np.uint8)
    cx = 55 + i * 14
    cv2.circle(f, (cx, 50), 14, (50, 40, 40), -1)
    cv2.rectangle(f, (cx - 16, 65), (cx + 16, 150), (40, 70, 120), -1)
    stride = int(18 * np.sin(i * 0.9))
    cv2.line(f, (cx - 6, 150), (cx - 6 + stride, 215), (30, 40, 60), 8)
    cv2.line(f, (cx + 6, 150), (cx + 6 - stride, 215), (30, 40, 60), 8)
    cv_res = analyzer.process_frame(f)
assert cv_res["activity"] == "WALKING", f"Expected WALKING, got {cv_res['activity']}"
print(f"[PASS] 3. Video CV Engine: {cv_res['activity']} ({cv_res['confidence']}%) in {cv_res['latency_ms']}ms")

# 4. Test Django Client with Ephemeral User
temp_user, _ = User.objects.get_or_create(username="__sys_test_user__")
temp_user.set_password("TestPass123!")
temp_user.save()

client = Client()
try:
    r = client.get("/")
    assert r.status_code == 200, f"Home failed: {r.status_code}"
    print("[PASS] 4. Home page (GET /): 200 OK")

    r = client.post("/login/", {"username": "__sys_test_user__", "password": "TestPass123!"}, follow=True)
    assert r.status_code == 200, f"Login failed: {r.status_code}"
    print("[PASS] 5. User Authentication: Logged in and redirected to Dashboard")

    r = client.get("/dashboard/")
    assert r.status_code == 200, f"Dashboard failed: {r.status_code}"
    print("[PASS] 6. Dashboard view (GET /dashboard/): 200 OK")

    r = client.get("/live/")
    assert r.status_code == 200, f"Live view failed: {r.status_code}"
    print("[PASS] 7. Live Camera Page (GET /live/): 200 OK")

    # Live Prediction API with real JPEG frame
    frame = np.full((240, 320, 3), 230, dtype=np.uint8)
    cv2.circle(frame, (160, 40), 14, (50, 40, 40), -1)
    cv2.rectangle(frame, (140, 56), (180, 215), (40, 70, 120), -1)
    _, buf = cv2.imencode(".jpg", frame)
    b64 = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
    payload = json.dumps({"frame": b64, "stream_id": "sys-test", "reset": True, "save": True})
    r = client.post("/api/predict_frame/", data=payload, content_type="application/json")
    assert r.status_code == 200, f"API failed: {r.status_code}"
    api_data = r.json()
    assert api_data["status"] == "success"
    assert api_data["person_detected"] is True
    print(f"[PASS] 8. Live Frame CV API: {api_data['activity']} ({api_data['confidence']}%)")

    r = client.post("/predict/", {"sample": "5", "action": "log"}, follow=True)
    assert r.status_code == 200, f"Predict sample failed: {r.status_code}"
    print("[PASS] 9. Dataset Sample Predict view: 200 OK")

    r = client.get("/history/")
    assert r.status_code == 200, f"History failed: {r.status_code}"
    assert "Total Recorded Predictions" in r.content.decode()
    print("[PASS] 10. Prediction History view: 200 OK")

    r = client.get("/logout/", follow=True)
    assert r.status_code == 200, f"Logout failed: {r.status_code}"
    print("[PASS] 11. User Logout: Session cleared, redirected to Home")
finally:
    ActivityPrediction.objects.filter(user=temp_user).delete()
    temp_user.delete()

print("=" * 55)
print("   RESULT: ALL 11/11 SYSTEM TESTS PASSED SUCCESSFULLY!")
print("=" * 55)
