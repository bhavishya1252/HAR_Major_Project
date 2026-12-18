import os
import sys
import json
import base64
import tempfile

import cv2
import numpy as np
from django.test import TestCase, Client
from django.contrib.auth.models import User
from django.core.files.uploadedfile import SimpleUploadedFile

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC_PATH = os.path.join(PROJECT_ROOT, "src")
if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

import har_predictor
import video_har
from .models import ActivityPrediction


def _encode_frame_b64(bgr_frame):
    ok, buf = cv2.imencode(".jpg", bgr_frame)
    assert ok
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _make_walking_frames(n=14):
    frames = []
    for i in range(n):
        f = np.full((240, 320, 3), 230, dtype=np.uint8)
        cx = 55 + i * 14
        cv2.circle(f, (cx, 50), 14, (50, 40, 40), -1)
        cv2.rectangle(f, (cx - 16, 65), (cx + 16, 150), (40, 70, 120), -1)
        stride = int(18 * np.sin(i * 0.9))
        cv2.line(f, (cx - 6, 150), (cx - 6 + stride, 215), (30, 40, 60), 8)
        cv2.line(f, (cx + 6, 150), (cx + 6 - stride, 215), (30, 40, 60), 8)
        frames.append(f)
    return frames


def _make_standing_frames(n=8):
    frames = []
    for _ in range(n):
        f = np.full((240, 320, 3), 230, dtype=np.uint8)
        cv2.circle(f, (160, 40), 14, (50, 40, 40), -1)
        cv2.rectangle(f, (140, 56), (180, 215), (40, 70, 120), -1)
        frames.append(f)
    return frames


def _make_laying_frames(n=8):
    frames = []
    for _ in range(n):
        f = np.full((240, 320, 3), 230, dtype=np.uint8)
        cv2.circle(f, (70, 195), 14, (50, 40, 40), -1)
        cv2.rectangle(f, (85, 180), (255, 218), (60, 60, 110), -1)
        frames.append(f)
    return frames


def _write_temp_avi(frames, fps=12.0):
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".avi")
    tmp.close()
    out = cv2.VideoWriter(tmp.name, cv2.VideoWriter_fourcc(*"MJPG"), fps, (320, 240))
    for f in frames:
        out.write(f)
    out.release()
    return tmp.name


class SensorPredictorTests(TestCase):
    def test_dataset_sample_prediction_matches_ground_truth(self):
        feat, actual, num, total = har_predictor.get_test_sample(1)
        self.assertIsNotNone(feat)
        self.assertEqual(total, 2947)
        res = har_predictor.predict(feat)
        self.assertEqual(res["activity"], actual)
        self.assertGreater(res["confidence"], 50.0)

    def test_invalid_feature_length_rejected(self):
        with self.assertRaises(ValueError):
            har_predictor.predict(np.zeros(10))

    def test_parse_sensor_text_single_and_batch(self):
        row = " ".join(["0.1"] * 561)
        mat = har_predictor.parse_sensor_text(f"f1,f2\n{row}\n{row}\n")
        self.assertEqual(mat.shape, (2, 561))
        batch_res = har_predictor.predict_batch(mat)
        self.assertEqual(batch_res["num_windows"], 2)
        self.assertIn(batch_res["activity"], har_predictor.ACTIVITIES)


class VideoCVTests(TestCase):
    def test_empty_scene_reports_no_person(self):
        analyzer = video_har.VideoActivityAnalyzer()
        blank = np.full((240, 320, 3), 45, dtype=np.uint8)
        res = None
        for _ in range(6):
            res = analyzer.process_frame(blank)
        self.assertEqual(res["activity"], "NO_PERSON")
        self.assertFalse(res["person_detected"])

    def test_static_postures_and_dynamic_motion(self):
        for frames, expected in [
            (_make_standing_frames(), "STANDING"),
            (_make_laying_frames(), "LAYING"),
            (_make_walking_frames(), "WALKING"),
        ]:
            analyzer = video_har.VideoActivityAnalyzer()
            res = None
            for f in frames:
                res = analyzer.process_frame(f)
            self.assertEqual(res["activity"], expected)
            self.assertTrue(res["person_detected"])

    def test_portrait_mobile_camera_preserves_aspect_ratio(self):
        analyzer = video_har.VideoActivityAnalyzer()
        res = None
        for _ in range(8):
            f = np.full((320, 240, 3), 230, dtype=np.uint8)
            cv2.circle(f, (120, 50), 14, (50, 40, 40), -1)
            cv2.rectangle(f, (100, 66), (140, 270), (40, 70, 120), -1)
            res = analyzer.process_frame(f)
        self.assertEqual(res["activity"], "STANDING")
        self.assertTrue(res["person_detected"])
        self.assertGreater(res["telemetry"]["aspect_ratio"], 2.0)

    def test_analyze_video_file_reads_actual_frames(self):
        walk_path = _write_temp_avi(_make_walking_frames(16))
        lay_path = _write_temp_avi(_make_laying_frames(10))
        try:
            walk_res = video_har.analyze_video_file(walk_path)
            lay_res = video_har.analyze_video_file(lay_path)
            self.assertEqual(walk_res["activity"], "WALKING")
            self.assertEqual(lay_res["activity"], "LAYING")
            self.assertGreater(walk_res["video_meta"]["frames_analyzed"], 0)
        finally:
            os.unlink(walk_path)
            os.unlink(lay_path)


class WebIntegrationTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="tester", password="secret123")
        self.client = Client()

    def test_auth_and_pages(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        h = self.client.get("/health/")
        self.assertEqual(h.status_code, 200)
        self.assertTrue(h.json()["model_loaded"])

        # Open redirect protection on login next parameter
        r_ext = self.client.post(
            "/login/?next=https://evil.example.com/phish",
            {"username": "tester", "password": "secret123"},
        )
        self.assertEqual(r_ext.status_code, 302)
        self.assertEqual(r_ext["Location"], "/dashboard/")

        self.assertEqual(self.client.get("/dashboard/").status_code, 200)
        self.assertEqual(self.client.get("/live/").status_code, 200)
        self.assertEqual(self.client.get("/predict/?sample=invalid").status_code, 200)

    def test_demo_samples_bundle_accurate(self):
        demo_path = os.path.join(PROJECT_ROOT, "models", "demo_test_samples.npz")
        self.assertTrue(os.path.exists(demo_path))
        demo = np.load(demo_path)
        self.assertEqual(len(demo["X"]), 30)
        correct = sum(
            1 for x, y in zip(demo["X"], demo["y"])
            if har_predictor.predict(x)["class_index"] == int(y)
        )
        self.assertGreaterEqual(correct, 27)

    def test_live_frame_api_requires_auth_and_frame(self):
        r_unauth = self.client.post("/api/predict_frame/", data="{}", content_type="application/json")
        self.assertEqual(r_unauth.status_code, 401)

        self.client.login(username="tester", password="secret123")
        r_missing = self.client.post("/api/predict_frame/", data="{}", content_type="application/json")
        self.assertEqual(r_missing.status_code, 400)

        frames = _make_walking_frames(14)
        last_data = None
        for idx, frame in enumerate(frames):
            payload = {
                "frame": _encode_frame_b64(frame),
                "stream_id": "test-stream",
                "reset": idx == 0,
                "save": idx == len(frames) - 1,
            }
            resp = self.client.post(
                "/api/predict_frame/",
                data=json.dumps(payload),
                content_type="application/json",
            )
            self.assertEqual(resp.status_code, 200)
            last_data = resp.json()

        self.assertEqual(last_data["status"], "success")
        self.assertEqual(last_data["activity"], "WALKING")
        self.assertTrue(last_data["saved"])
        self.assertEqual(ActivityPrediction.objects.filter(user=self.user).count(), 1)

    def test_upload_sensor_and_video(self):
        self.client.login(username="tester", password="secret123")

        # Valid 561-feature sensor file
        feat, actual, _, _ = har_predictor.get_test_sample(1)
        txt_bytes = (" ".join(str(float(v)) for v in feat) + "\n").encode("utf-8")
        sensor_file = SimpleUploadedFile("sample.txt", txt_bytes, content_type="text/plain")
        r = self.client.post("/upload/", {"file": sensor_file})
        self.assertEqual(r.status_code, 200)
        self.assertIn(actual, r.content.decode())

        # Invalid sensor file (too few features)
        bad_file = SimpleUploadedFile("bad.csv", b"1.0,2.0,3.0", content_type="text/csv")
        r_bad = self.client.post("/upload/", {"file": bad_file})
        self.assertEqual(r_bad.status_code, 200)
        self.assertIn("561", r_bad.content.decode())

        # Real AVI video upload
        avi_path = _write_temp_avi(_make_walking_frames(14))
        try:
            with open(avi_path, "rb") as f:
                vid = SimpleUploadedFile("walk.avi", f.read(), content_type="video/avi")
            r_vid = self.client.post("/upload/", {"file": vid})
            self.assertEqual(r_vid.status_code, 200)
            self.assertIn("WALKING", r_vid.content.decode())
        finally:
            os.unlink(avi_path)
