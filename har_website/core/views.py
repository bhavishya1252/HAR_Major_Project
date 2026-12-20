import os
import sys
import json
import tempfile
import numpy as np

from django.shortcuts import render, redirect
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.models import User
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.db.models import Avg, Count
from django.http import JsonResponse
from django.utils.http import url_has_allowed_host_and_scheme

# Connect to src module
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC_PATH = os.path.join(PROJECT_ROOT, "src")
if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

import har_predictor
import video_har
from .models import ActivityPrediction


def health_check(request):
    """Health check endpoint for container and cloud deployments."""
    weights = har_predictor.load_weights()
    return JsonResponse({
        "status": "ok",
        "model_loaded": weights is not None,
        "cv_backend": "opencv" if video_har.HAS_CV2 else "numpy-pillow",
    })


def home(request):
    """Landing Page"""
    return render(request, "core/home.html")


def register_view(request):
    """User Registration"""
    if request.user.is_authenticated:
        return redirect("dashboard")

    if request.method == "POST":
        username = request.POST.get("username", "").strip()
        email = request.POST.get("email", "").strip()
        password = request.POST.get("password", "")
        confirm_password = request.POST.get("confirm_password", "")

        if not username or not password:
            messages.error(request, "Username and password are required.")
            return render(request, "core/register.html")

        if password != confirm_password:
            messages.error(request, "Passwords do not match!")
            return render(request, "core/register.html")

        if len(password) < 4:
            messages.error(request, "Password must be at least 4 characters long.")
            return render(request, "core/register.html")

        if User.objects.filter(username=username).exists():
            messages.error(request, f"Username '{username}' is already taken.")
            return render(request, "core/register.html")

        user = User.objects.create_user(username=username, email=email, password=password)
        login(request, user)
        messages.success(request, f"Welcome to HAR, {username}! Your account has been created.")
        return redirect("dashboard")

    return render(request, "core/register.html")


def login_view(request):
    """User Login"""
    if request.user.is_authenticated:
        return redirect("dashboard")

    raw_next = request.POST.get("next") or request.GET.get("next") or ""
    if raw_next and url_has_allowed_host_and_scheme(
        raw_next,
        allowed_hosts={request.get_host()},
        require_https=request.is_secure(),
    ):
        next_url = raw_next
    else:
        next_url = "dashboard"

    if request.method == "POST":
        username = request.POST.get("username", "").strip()
        password = request.POST.get("password", "")

        user = authenticate(request, username=username, password=password)
        if user is not None:
            login(request, user)
            messages.success(request, f"Welcome back, {username}!")
            return redirect(next_url)
        messages.error(request, "Invalid username or password. Please try again.")

    return render(request, "core/login.html", {"next": raw_next})


def logout_view(request):
    """User Logout"""
    logout(request)
    messages.info(request, "You have been logged out successfully.")
    return redirect("home")


@login_required
def dashboard(request):
    """Main Dashboard"""
    user_preds = ActivityPrediction.objects.filter(user=request.user)
    total_predictions = user_preds.count()
    recent_predictions = user_preds[:6]

    top_act = user_preds.values("activity").annotate(c=Count("activity")).order_by("-c").first()
    most_common = top_act["activity"] if top_act else "None yet"

    avg_conf_val = user_preds.aggregate(avg_c=Avg("confidence"))["avg_c"]
    avg_confidence = f"{avg_conf_val:.1f}%" if avg_conf_val is not None else "--"

    context = {
        "total_predictions": total_predictions,
        "recent_predictions": recent_predictions,
        "most_common_activity": most_common,
        "avg_confidence": avg_confidence,
        "model_accuracy": "93.38%",
        "active_page": "dashboard",
    }
    return render(request, "core/dashboard.html", context)


@login_required
def live_recognition(request):
    """Live Camera & Video Stream Recognition Page"""
    return render(request, "core/live.html")


def predict_frame_api(request):
    """
    Real-time Computer Vision API for browser webcam / live video frames.
    Expects JSON POST with base64-encoded image in 'frame'.
    """
    if request.method != "POST":
        return JsonResponse({"status": "error", "message": "POST required"}, status=405)

    if not request.user.is_authenticated:
        return JsonResponse({"status": "error", "message": "Authentication required"}, status=401)

    try:
        data = json.loads(request.body.decode("utf-8"))
        frame_b64 = data.get("frame") or data.get("image")
        if not frame_b64:
            return JsonResponse(
                {"status": "error", "message": "Missing video frame payload ('frame')."},
                status=400,
            )

        stream_id = str(data.get("stream_id", "live"))[:48]
        session_key = f"user:{request.user.id}:{stream_id}"
        reset_stream = bool(data.get("reset", False))

        bgr_frame = video_har.decode_base64_image(frame_b64)
        result = video_har.analyze_live_frame(
            bgr_frame, session_id=session_key, reset=reset_stream
        )

        saved = False
        explicit_save = bool(data.get("save", False))
        auto_save_changed = (
            bool(data.get("auto_save", False))
            and result["activity"] != data.get("last_activity")
            and result["confidence"] >= 55.0
        )
        if (
            (explicit_save or auto_save_changed)
            and result["person_detected"]
            and result["activity"] != "NO_PERSON"
        ):
            telemetry = result.get("telemetry", {})
            ActivityPrediction.objects.create(
                user=request.user,
                activity=result["activity"],
                confidence=result["confidence"],
                source="Live Camera",
                details=(
                    f"Live CV stream | Detector: {result['detector_source']} | "
                    f"Motion: {result['motion_score']:.1f} | "
                    f"Aspect: {telemetry.get('aspect_ratio', 0.0):.2f}"
                ),
            )
            saved = True

        return JsonResponse({
            "status": "success",
            "activity": result["activity"],
            "confidence": result["confidence"],
            "icon": result["icon"],
            "probabilities": result["probabilities"],
            "person_detected": result["person_detected"],
            "detector_source": result["detector_source"],
            "person_box": result["person_box"],
            "face_box": result["face_box"],
            "motion_score": result["motion_score"],
            "flow_vector": result["flow_vector"],
            "telemetry": result["telemetry"],
            "latency_ms": result["latency_ms"],
            "saved": saved,
        })
    except ValueError as e:
        return JsonResponse({"status": "error", "message": str(e)}, status=400)
    except Exception as e:
        return JsonResponse({"status": "error", "message": str(e)}, status=500)


@login_required
def predict_sample_view(request):
    """Test Dataset Sample Prediction Page"""
    X_test, y_test = har_predictor.load_test_dataset()
    total_samples = len(X_test) if X_test is not None else 0

    raw_sample = request.POST.get("sample") or request.GET.get("sample") or "1"
    try:
        sample_num = int(raw_sample)
    except (TypeError, ValueError):
        sample_num = 1
    sample_num = max(1, min(sample_num, total_samples if total_samples > 0 else 1))

    # Build quick sample jump map (first sample of each activity)
    activity_samples = {}
    for act in har_predictor.ACTIVITIES:
        matches = har_predictor.get_samples_by_activity(act, count=1)
        if matches:
            activity_samples[act] = matches[0]

    result = None
    actual_activity = None

    if total_samples > 0:
        feat, actual_activity, sample_num, total_samples = har_predictor.get_test_sample(sample_num)
        result = har_predictor.predict(feat)

        should_log = (
            (request.method == "POST" and request.POST.get("action") == "log")
            or request.GET.get("log") == "1"
        )
        if should_log:
            ActivityPrediction.objects.create(
                user=request.user,
                activity=result["activity"],
                confidence=result["confidence"],
                source="Dataset Sample",
                details=f"Test sample #{sample_num} (Actual: {actual_activity})",
            )
            messages.success(
                request,
                f"Logged Sample #{sample_num}: {result['activity']} ({result['confidence']}%) to History.",
            )
            if request.method == "POST":
                return redirect(f"{request.path}?sample={sample_num}")

    context = {
        "sample_num": sample_num,
        "total_samples": total_samples,
        "is_demo": har_predictor.is_demo_dataset(),
        "result": result,
        "actual_activity": actual_activity,
        "is_correct": (result["activity"] == actual_activity) if result else False,
        "activities_list": har_predictor.ACTIVITIES,
        "activity_samples": activity_samples,
    }
    return render(request, "core/predict.html", context)


@login_required
def upload_view(request):
    """Upload Sensor File (.txt/.csv) or Video (.mp4/.avi/.mov/.mkv/.webm) for HAR classification"""
    result = None
    file_name = None
    file_type = None

    if request.method == "POST":
        uploaded_file = request.FILES.get("file")
        if not uploaded_file:
            messages.error(request, "Please select a sensor or video file to upload.")
            return render(request, "core/upload.html", {"result": None, "file_name": None})

        file_name = uploaded_file.name
        ext = os.path.splitext(file_name)[1].lower()

        try:
            if ext in (".txt", ".csv"):
                file_type = "sensor"
                text = uploaded_file.read().decode("utf-8", errors="ignore").strip()
                mat = har_predictor.parse_sensor_text(text)
                result = har_predictor.predict_batch(mat)

                ActivityPrediction.objects.create(
                    user=request.user,
                    activity=result["activity"],
                    confidence=result["confidence"],
                    source="Uploaded Sensor File",
                    details=f"File: {file_name} ({result['num_windows']} window(s), 561 features)",
                )
                messages.success(
                    request,
                    f"Sensor file analyzed ({result['num_windows']} window(s)): "
                    f"{result['activity']} ({result['confidence']}%)",
                )

            elif ext in (".mp4", ".avi", ".mov", ".mkv", ".webm"):
                file_type = "video"
                tmp_path = None
                try:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                        for chunk in uploaded_file.chunks():
                            tmp.write(chunk)
                        tmp_path = tmp.name

                    result = video_har.analyze_video_file(tmp_path)
                finally:
                    if tmp_path and os.path.exists(tmp_path):
                        os.unlink(tmp_path)

                meta = result["video_meta"]
                if result["activity"] == "NO_PERSON":
                    messages.warning(
                        request,
                        f"Video processed ({meta['frames_analyzed']} frames), "
                        "but no person or significant activity motion was detected.",
                    )
                else:
                    ActivityPrediction.objects.create(
                        user=request.user,
                        activity=result["activity"],
                        confidence=result["confidence"],
                        source="Uploaded Video",
                        details=(
                            f"Video: {file_name} ({meta['duration_sec']}s, "
                            f"{meta['resolution']}, {meta['frames_analyzed']} frames)"
                        ),
                    )
                    messages.success(
                        request,
                        f"Video analyzed ({meta['frames_analyzed']} frames): "
                        f"{result['activity']} ({result['confidence']}%)",
                    )
            else:
                messages.error(
                    request,
                    "Unsupported file format. Please upload .txt/.csv sensor data or .mp4/.avi/.mov/.mkv/.webm video.",
                )

        except Exception as e:
            messages.error(request, f"Error processing file: {str(e)}")
            result = None

    return render(
        request,
        "core/upload.html",
        {"result": result, "file_name": file_name, "file_type": file_type},
    )


@login_required
def history_view(request):
    """Prediction History Page"""
    if request.method == "POST" and request.POST.get("action") == "clear":
        ActivityPrediction.objects.filter(user=request.user).delete()
        messages.success(request, "Prediction history cleared.")
        return redirect("history")

    predictions = ActivityPrediction.objects.filter(user=request.user)
    return render(request, "core/history.html", {"predictions": predictions})
