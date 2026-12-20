"""
Computer Vision Human Activity Recognition (Video & Live Camera Engine)
Performs real-time optical flow, person/posture detection, and temporal
activity classification using OpenCV and NumPy.
"""

import os
import io
import time
import base64
import threading
import numpy as np

try:
    import cv2
    HAS_CV2 = True
except Exception:
    cv2 = None
    HAS_CV2 = False

try:
    from PIL import Image
except Exception:
    Image = None

ACTIVITIES = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
]

ACTIVITY_ICONS = {
    "WALKING": "🚶",
    "WALKING_UPSTAIRS": "🧗",
    "WALKING_DOWNSTAIRS": "🚵",
    "SITTING": "🪑",
    "STANDING": "🧍",
    "LAYING": "🛌",
    "NO_PERSON": "📷",
}

_CASCADE_DIR = getattr(getattr(cv2, "data", None), "haarcascades", "") if HAS_CV2 else ""


def _load_cascade(filename):
    if not HAS_CV2:
        return None
    path = os.path.join(_CASCADE_DIR, filename) if _CASCADE_DIR else ""
    if path and os.path.exists(path):
        clf = cv2.CascadeClassifier(path)
        if not clf.empty():
            return clf
    return None


def _softmax(logits, temperature=1.0):
    arr = np.asarray(logits, dtype=np.float64) / max(temperature, 1e-5)
    arr = arr - np.max(arr)
    exp_arr = np.exp(arr)
    return exp_arr / np.sum(exp_arr)


def _contours_bounding_box(contours, frame_w, frame_h):
    """Compute normalized union bounding box (x, y, w, h) and fractional area for contours."""
    xs, ys, x2s, y2s = [], [], [], []
    total_area = 0.0
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        xs.append(x)
        ys.append(y)
        x2s.append(x + w)
        y2s.append(y + h)
        total_area += cv2.contourArea(c)
    bx, by = min(xs), min(ys)
    bw, bh = max(x2s) - bx, max(y2s) - by
    box = (bx / frame_w, by / frame_h, bw / frame_w, bh / frame_h)
    return box, total_area / float(frame_w * frame_h)


class VideoActivityAnalyzer:
    """
    Stateful temporal CV analyzer for live camera streams and video files.
    Extracts dense Farneback optical flow, HOG full-body / Haar face & upper-body
    detections, and foreground silhouette geometry over a sliding window.
    """

    WORK_W = 320
    WORK_H = 240
    FLOW_W = 160
    FLOW_H = 120
    WINDOW_SIZE = 12

    def __init__(self, ema_alpha=0.45):
        self._lock = threading.Lock()
        self.ema_alpha = ema_alpha
        self.frame_index = 0
        self.prev_flow_gray = None
        self.history = []
        self.smoothed_probs = None
        self.last_hog_box = None
        self.last_fg_box = None
        self.last_fg_age = 0
        self.last_updated = time.time()

        self.hog = None
        if HAS_CV2:
            self.hog = cv2.HOGDescriptor()
            self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

        self.face_cascade = _load_cascade("haarcascade_frontalface_default.xml")
        self.profile_cascade = _load_cascade("haarcascade_profileface.xml")
        self.upperbody_cascade = _load_cascade("haarcascade_upperbody.xml")

        self.bg_subtractor = (
            cv2.createBackgroundSubtractorMOG2(history=80, varThreshold=28, detectShadows=False)
            if HAS_CV2
            else None
        )
        self.bg_ema = None

    def _detect_face_and_upperbody(self, gray_work):
        work_h, work_w = gray_work.shape[:2]
        face_box = None
        upper_box = None

        if self.face_cascade is not None:
            faces = self.face_cascade.detectMultiScale(
                gray_work, scaleFactor=1.15, minNeighbors=4, minSize=(22, 22)
            )
            if len(faces) > 0:
                x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
                face_box = (x / work_w, y / work_h, w / work_w, h / work_h)

        if face_box is None and self.profile_cascade is not None:
            profiles = self.profile_cascade.detectMultiScale(
                gray_work, scaleFactor=1.15, minNeighbors=4, minSize=(22, 22)
            )
            if len(profiles) > 0:
                x, y, w, h = max(profiles, key=lambda b: b[2] * b[3])
                face_box = (x / work_w, y / work_h, w / work_w, h / work_h)

        if self.upperbody_cascade is not None:
            uppers = self.upperbody_cascade.detectMultiScale(
                gray_work, scaleFactor=1.15, minNeighbors=3, minSize=(45, 45)
            )
            if len(uppers) > 0:
                x, y, w, h = max(uppers, key=lambda b: b[2] * b[3])
                upper_box = (x / work_w, y / work_h, w / work_w, h / work_h)

        return face_box, upper_box

    def _detect_hog(self, gray_work):
        if not HAS_CV2 or self.hog is None:
            return None
        work_h, work_w = gray_work.shape[:2]
        # Run HOG every 2nd frame for low latency, reusing immediate prior box in between
        if self.frame_index % 2 == 0 or self.last_hog_box is None:
            boxes, weights = self.hog.detectMultiScale(
                gray_work, winStride=(8, 8), padding=(4, 4), scale=1.08
            )
            if len(boxes) > 0:
                best_idx = int(np.argmax(weights))
                if float(weights[best_idx]) > 0.35:
                    x, y, w, h = boxes[best_idx]
                    self.last_hog_box = (
                        max(0.0, x / work_w),
                        max(0.0, y / work_h),
                        min(1.0, w / work_w),
                        min(1.0, h / work_h),
                    )
                else:
                    self.last_hog_box = None
            else:
                self.last_hog_box = None
        return self.last_hog_box

    def _detect_clean_bg_subject(self, bgr_work, work_w, work_h, kernel=None):
        """Static clean-background subject fallback (handles stationary subjects from frame 0)."""
        border = np.concatenate([
            bgr_work[:6, :, :].reshape(-1, 3),
            bgr_work[-6:, :, :].reshape(-1, 3),
            bgr_work[:, :6, :].reshape(-1, 3),
            bgr_work[:, -6:, :].reshape(-1, 3),
        ], axis=0)
        if float(np.mean(np.std(border, axis=0))) >= 18.0:
            return None, 0.0

        bg_color = np.median(border, axis=0)
        diff = np.linalg.norm(bgr_work.astype(np.float32) - bg_color.astype(np.float32), axis=2)

        if HAS_CV2 and kernel is not None:
            salient = (diff > 24.0).astype(np.uint8) * 255
            salient = cv2.morphologyEx(salient, cv2.MORPH_OPEN, kernel)
            salient = cv2.morphologyEx(salient, cv2.MORPH_CLOSE, kernel)
            s_contours, _ = cv2.findContours(salient, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            work_area = float(work_w * work_h)
            s_valid = [
                c for c in s_contours
                if 0.015 * work_area <= cv2.contourArea(c) <= 0.78 * work_area
            ]
            if s_valid:
                return _contours_bounding_box(s_valid, work_w, work_h)
            return None, 0.0

        ys, xs = np.where(diff > 24.0)
        area_ratio = len(xs) / float(work_w * work_h)
        if 0.015 <= area_ratio <= 0.78:
            bx, by = int(xs.min()), int(ys.min())
            bw, bh = max(1, int(xs.max()) - bx), max(1, int(ys.max()) - by)
            return (bx / work_w, by / work_h, bw / work_w, bh / work_h), area_ratio
        return None, 0.0

    def _get_cached_fg_box(self):
        """Hold foreground box briefly after a moving subject stops and is absorbed by background model."""
        if self.last_fg_box is not None and self.last_fg_age < 15:
            self.last_fg_age += 1
            return self.last_fg_box, 0.02
        self.last_fg_box = None
        return None, 0.0

    def _extract_foreground_box(self, gray_flow, bgr_work, motion_active_ratio):
        flow_h, flow_w = gray_flow.shape[:2]
        work_h, work_w = bgr_work.shape[:2]
        kernel = None

        if HAS_CV2:
            lr = 0.002 if motion_active_ratio > 0.04 else 0.008
            fg_mask = self.bg_subtractor.apply(gray_flow, learningRate=lr)
            if self.frame_index == 0:
                fg_mask[:] = 0
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
            fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)

            contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            frame_area = float(flow_w * flow_h)
            valid = [c for c in contours if cv2.contourArea(c) >= 0.015 * frame_area]
            if valid:
                fg_box, area_ratio = _contours_bounding_box(valid, flow_w, flow_h)
                self.last_fg_box = fg_box
                self.last_fg_age = 0
                return fg_box, area_ratio
        else:
            gf = gray_flow.astype(np.float32)
            if self.bg_ema is None or self.bg_ema.shape != gf.shape:
                self.bg_ema = gf.copy()
            else:
                diff_bg = np.abs(gf - self.bg_ema) > 18.0
                self.bg_ema = 0.96 * self.bg_ema + 0.04 * gf
                ys, xs = np.where(diff_bg)
                if len(xs) > int(0.015 * flow_w * flow_h):
                    bx, by = int(xs.min()), int(ys.min())
                    bw, bh = max(1, int(xs.max()) - bx), max(1, int(ys.max()) - by)
                    fg_box = (bx / flow_w, by / flow_h, bw / flow_w, bh / flow_h)
                    self.last_fg_box = fg_box
                    self.last_fg_age = 0
                    return fg_box, len(xs) / float(flow_w * flow_h)

        fg_box, area_ratio = self._detect_clean_bg_subject(bgr_work, work_w, work_h, kernel=kernel)
        if fg_box is not None:
            self.last_fg_box = fg_box
            self.last_fg_age = 0
            return fg_box, area_ratio

        return self._get_cached_fg_box()

    def _compute_optical_flow(self, gray_flow):
        flow_h, flow_w = gray_flow.shape[:2]
        metrics = {
            "mean_mag": 0.0,
            "active_ratio": 0.0,
            "active_mag": 0.0,
            "vx_abs": 0.0,
            "vy_abs": 0.0,
            "vx_signed": 0.0,
            "vy_signed": 0.0,
            "spread": 0.0,
        }
        if self.prev_flow_gray is None or self.prev_flow_gray.shape != gray_flow.shape:
            self.prev_flow_gray = gray_flow
            return metrics

        if HAS_CV2:
            flow = cv2.calcOpticalFlowFarneback(
                self.prev_flow_gray, gray_flow, None,
                pyr_scale=0.5, levels=3, winsize=15,
                iterations=3, poly_n=5, poly_sigma=1.2, flags=0
            )
            self.prev_flow_gray = gray_flow
            fx = flow[..., 0]
            fy = flow[..., 1]
        else:
            # Pure-NumPy gradient optical flow fallback
            prev_f = self.prev_flow_gray.astype(np.float32)
            curr_f = gray_flow.astype(np.float32)
            self.prev_flow_gray = gray_flow
            dt = curr_f - prev_f
            gy, gx = np.gradient(0.5 * (prev_f + curr_f))
            denom = gx * gx + gy * gy + 25.0
            fx = np.clip(-dt * gx / denom, -8.0, 8.0)
            fy = np.clip(-dt * gy / denom, -8.0, 8.0)
        mag = np.sqrt(fx * fx + fy * fy)

        # Threshold above camera sensor grain
        active = mag > 0.65
        metrics["mean_mag"] = float(np.mean(mag))
        metrics["active_ratio"] = float(np.mean(active))

        if np.any(active):
            metrics["active_mag"] = float(np.mean(mag[active]))
            metrics["vx_abs"] = float(np.mean(np.abs(fx[active])))
            metrics["vy_abs"] = float(np.mean(np.abs(fy[active])))
            metrics["vx_signed"] = float(np.mean(fx[active]))
            metrics["vy_signed"] = float(np.mean(fy[active]))
            ys, xs = np.where(active)
            if len(xs) > 3:
                metrics["spread"] = float(
                    0.5 * (np.std(xs) / flow_w + np.std(ys) / flow_h)
                )

        return metrics

    def _resolve_person_box(self, hog_box, fg_box, upper_box, face_box):
        if hog_box is not None:
            return hog_box, "fullbody"
        if fg_box is not None:
            # Expand silhouette upwards if face is detected above it
            if face_box is not None:
                x1 = min(fg_box[0], face_box[0])
                y1 = min(fg_box[1], face_box[1])
                x2 = max(fg_box[0] + fg_box[2], face_box[0] + face_box[2])
                y2 = max(fg_box[1] + fg_box[3], face_box[1] + face_box[3])
                return (x1, y1, x2 - x1, y2 - y1), "silhouette+face"
            return fg_box, "silhouette"
        if upper_box is not None:
            return upper_box, "upperbody"
        if face_box is not None:
            fx, fy, fw, fh = face_box
            bx = max(0.0, fx - fw * 0.7)
            by = fy
            bw = min(1.0 - bx, fw * 2.4)
            bh = min(1.0 - by, fh * 2.8)
            return (bx, by, bw, bh), "face"
        return None, "none"

    def _classify_window(self):
        if not self.history:
            return "NO_PERSON", 0.0, {a: 0.0 for a in ACTIVITIES}, {}

        recent = self.history[-self.WINDOW_SIZE:]
        n = len(recent)

        person_frames = [r for r in recent if r["person_detected"]]
        person_ratio = len(person_frames) / n

        mags = np.array([r["flow"]["mean_mag"] for r in recent], dtype=np.float64)
        active_ratios = np.array([r["flow"]["active_ratio"] for r in recent], dtype=np.float64)
        vx_abs_arr = np.array([r["flow"]["vx_abs"] for r in recent], dtype=np.float64)
        vy_abs_arr = np.array([r["flow"]["vy_abs"] for r in recent], dtype=np.float64)
        vx_signed_arr = np.array([r["flow"]["vx_signed"] for r in recent], dtype=np.float64)
        vy_signed_arr = np.array([r["flow"]["vy_signed"] for r in recent], dtype=np.float64)
        spreads = np.array([r["flow"]["spread"] for r in recent], dtype=np.float64)

        mean_mag = float(np.mean(mags))
        peak_mag = float(np.percentile(mags, 80))
        mean_active = float(np.mean(active_ratios))
        motion_energy = 0.65 * mean_mag + 0.35 * peak_mag

        # No person detected and almost zero motion -> honest standby
        if person_ratio < 0.25 and motion_energy < 0.14 and mean_active < 0.02:
            self.smoothed_probs = None
            return "NO_PERSON", 0.0, {a: 0.0 for a in ACTIVITIES}, {
                "motion_energy": round(motion_energy, 3),
                "person_ratio": round(person_ratio, 2),
                "aspect_ratio": 0.0,
                "centroid_y": 0.0,
                "vx_abs": 0.0,
                "vy_signed": 0.0,
            }

        # Weight directional flow by active pixel ratio so idle noise frames don't dilute motion
        weights = np.maximum(active_ratios, 1e-4)
        w_sum = float(np.sum(weights))
        vx_abs = float(np.sum(vx_abs_arr * weights) / w_sum)
        vy_abs = float(np.sum(vy_abs_arr * weights) / w_sum)
        vy_signed = float(np.sum(vy_signed_arr * weights) / w_sum)
        mean_spread = float(np.mean(spreads))

        # Horizontal gait oscillation (variance + sign changes of vx_signed)
        vx_std = float(np.std(vx_signed_arr))

        # Posture geometry across detected person frames
        if person_frames:
            aspects = [r["aspect"] for r in person_frames]
            cys = [r["centroid_y"] for r in person_frames]
            aspect_ratio = float(np.median(aspects))
            centroid_y = float(np.median(cys))
            face_ratio = float(np.mean([1.0 if r["face_box"] else 0.0 for r in person_frames]))
            face_hs = [r["face_box"][3] for r in person_frames if r["face_box"]]
            median_face_h = float(np.median(face_hs)) if face_hs else 0.0
            hog_ratio = float(np.mean([1.0 if r["hog_box"] else 0.0 for r in person_frames]))
            # Vertical centroid drift across window (negative = moving up, positive = moving down)
            if len(cys) >= 4:
                t = np.arange(len(cys), dtype=np.float64)
                centroid_vy = float(np.polyfit(t, cys, 1)[0])
            else:
                centroid_vy = 0.0
        else:
            aspect_ratio = 1.2
            centroid_y = 0.5
            face_ratio = 0.0
            median_face_h = 0.0
            hog_ratio = 0.0
            centroid_vy = 0.0

        # Dynamic vs Static transition:
        # Walking/stairs produce sustained multi-frame flow (motion_energy > ~0.22 and active_ratio > ~0.04)
        is_dynamic = float(np.clip((motion_energy - 0.18) / 0.35, 0.0, 1.0))
        if mean_active < 0.035 and motion_energy < 0.28:
            is_dynamic *= 0.35
        if mean_spread > 0.14 and motion_energy > 0.20:
            is_dynamic = max(is_dynamic, float(np.clip((motion_energy - 0.14) / 0.30, 0.0, 1.0)))
        is_static = 1.0 - is_dynamic

        # Vertical directional signal:
        # Optical flow vy_signed < 0 means upward motion; centroid_vy < 0 also means moving upward.
        up_signal = max(0.0, -vy_signed) * 1.1 + max(0.0, -centroid_vy * 45.0)
        down_signal = max(0.0, vy_signed) * 1.1 + max(0.0, centroid_vy * 45.0)
        vert_consistency = abs(vy_signed) / (vy_abs + 0.25)

        # Logits for [WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, SITTING, STANDING, LAYING]
        logits = np.zeros(6, dtype=np.float64)

        # Dynamic class logits
        horiz_gait = vx_abs + vx_std * 0.8 + (1.0 - vert_consistency) * 1.2
        logits[0] = (
            -2.0
            + is_dynamic * (4.2 + 0.9 * min(horiz_gait, 3.0) - 1.4 * max(up_signal, down_signal) * vert_consistency)
        )
        logits[1] = (
            -2.4
            + is_dynamic * (2.6 + 1.8 * min(up_signal, 3.5) * (0.4 + 0.6 * vert_consistency) - 0.8 * down_signal)
        )
        logits[2] = (
            -2.4
            + is_dynamic * (2.6 + 1.8 * min(down_signal, 3.5) * (0.4 + 0.6 * vert_consistency) - 0.8 * up_signal)
        )

        # Static posture logits
        # SITTING: compact aspect (0.85..1.55) OR close-up webcam face/upperbody
        sit_posture = 0.0
        if 0.88 <= aspect_ratio <= 1.58:
            sit_posture += 2.6
        if face_ratio > 0.3 and median_face_h >= 0.13 and hog_ratio < 0.25:
            sit_posture += 2.2
        if 0.32 <= centroid_y <= 0.68 and aspect_ratio < 1.6:
            sit_posture += 0.8

        # STANDING: tall upright aspect (> 1.55) or HOG full-body detection
        stand_posture = 0.0
        if aspect_ratio > 1.58:
            stand_posture += 2.8 + min(1.5, (aspect_ratio - 1.58) * 1.5)
        if hog_ratio > 0.25:
            stand_posture += 2.5
        if face_ratio > 0.3 and median_face_h < 0.13 and centroid_y < 0.55:
            stand_posture += 1.2

        # LAYING: wide horizontal silhouette (aspect < 0.88) or very low centroid with horizontal span
        lay_posture = 0.0
        if aspect_ratio < 0.88:
            lay_posture += 3.2 + min(2.0, (0.88 - aspect_ratio) * 3.0)
        if centroid_y > 0.66 and aspect_ratio < 1.1:
            lay_posture += 1.8
        if face_ratio > 0.2 and centroid_y > 0.72:
            lay_posture += 1.0

        logits[3] = -1.5 + is_static * (1.8 + sit_posture)
        logits[4] = -1.5 + is_static * (1.8 + stand_posture)
        logits[5] = -1.8 + is_static * (1.4 + lay_posture)

        raw_probs = _softmax(logits, temperature=1.0)
        if self.smoothed_probs is None:
            self.smoothed_probs = raw_probs
        else:
            self.smoothed_probs = self.ema_alpha * raw_probs + (1.0 - self.ema_alpha) * self.smoothed_probs
            self.smoothed_probs /= np.sum(self.smoothed_probs)

        best_idx = int(np.argmax(self.smoothed_probs))
        activity = ACTIVITIES[best_idx]
        confidence = round(float(self.smoothed_probs[best_idx]) * 100.0, 2)
        prob_dict = {
            ACTIVITIES[i]: round(float(self.smoothed_probs[i]) * 100.0, 2)
            for i in range(len(ACTIVITIES))
        }

        telemetry = {
            "motion_energy": round(motion_energy, 3),
            "active_ratio": round(mean_active, 3),
            "aspect_ratio": round(aspect_ratio, 2),
            "centroid_y": round(centroid_y, 2),
            "vx_abs": round(vx_abs, 2),
            "vy_signed": round(vy_signed, 2),
            "person_ratio": round(person_ratio, 2),
        }
        return activity, confidence, prob_dict, telemetry

    def process_frame(self, bgr_frame):
        """Process one BGR frame and return real-time classification + CV telemetry."""
        t0 = time.time()
        self.last_updated = t0

        if bgr_frame is None or bgr_frame.size == 0:
            raise ValueError("Empty video frame")

        orig_h, orig_w = bgr_frame.shape[:2]
        work_w = self.WORK_W
        work_h = max(120, min(480, int(round(work_w * orig_h / max(orig_w, 1)))))
        flow_w = self.FLOW_W
        flow_h = max(60, min(240, int(round(flow_w * orig_h / max(orig_w, 1)))))

        if self.prev_flow_gray is not None and self.prev_flow_gray.shape != (flow_h, flow_w):
            self.bg_subtractor = (
                cv2.createBackgroundSubtractorMOG2(history=80, varThreshold=28, detectShadows=False)
                if HAS_CV2
                else None
            )
            self.bg_ema = None

        if HAS_CV2:
            bgr_work = cv2.resize(bgr_frame, (work_w, work_h))
            gray_work = cv2.cvtColor(bgr_work, cv2.COLOR_BGR2GRAY)
            gray_flow = cv2.GaussianBlur(
                cv2.resize(gray_work, (flow_w, flow_h)), (5, 5), 0
            )
        else:
            if Image is None:
                raise RuntimeError("Neither OpenCV nor Pillow is installed.")
            rgb_img = Image.fromarray(bgr_frame[:, :, ::-1])
            bgr_work = np.asarray(rgb_img.resize((work_w, work_h), Image.Resampling.BILINEAR))[:, :, ::-1]
            gray_work = np.asarray(
                rgb_img.resize((work_w, work_h), Image.Resampling.BILINEAR).convert("L")
            )
            gray_flow = np.asarray(
                rgb_img.resize((flow_w, flow_h), Image.Resampling.BILINEAR).convert("L")
            )

        flow_metrics = self._compute_optical_flow(gray_flow)
        face_box, upper_box = self._detect_face_and_upperbody(gray_work)
        hog_box = self._detect_hog(gray_work)
        fg_box, fg_area = self._extract_foreground_box(
            gray_flow, bgr_work, flow_metrics["active_ratio"]
        )

        person_box, box_source = self._resolve_person_box(hog_box, fg_box, upper_box, face_box)
        person_detected = person_box is not None

        if person_box is not None:
            px, py, pw, ph = person_box
            phys_w = max(pw * work_w, 1.0)
            phys_h = max(ph * work_h, 1.0)
            aspect = phys_h / phys_w
            centroid_y = py + ph * 0.5
        else:
            aspect = 0.0
            centroid_y = 0.0

        self.history.append({
            "flow": flow_metrics,
            "person_detected": person_detected,
            "person_box": person_box,
            "hog_box": hog_box,
            "face_box": face_box,
            "aspect": aspect,
            "centroid_y": centroid_y,
            "fg_area": fg_area,
        })
        if len(self.history) > self.WINDOW_SIZE * 2:
            self.history.pop(0)

        self.frame_index += 1
        activity, confidence, probabilities, telemetry = self._classify_window()
        latency_ms = round((time.time() - t0) * 1000.0, 1)

        return {
            "activity": activity,
            "confidence": confidence,
            "icon": ACTIVITY_ICONS.get(activity, "🏃"),
            "probabilities": probabilities,
            "person_detected": person_detected,
            "detector_source": box_source,
            "person_box": [round(float(v), 4) for v in person_box] if person_box else None,
            "face_box": [round(float(v), 4) for v in face_box] if face_box else None,
            "motion_score": round(flow_metrics["mean_mag"] * 10.0, 2),
            "flow_vector": [
                round(flow_metrics["vx_signed"], 3),
                round(flow_metrics["vy_signed"], 3),
            ],
            "telemetry": telemetry,
            "latency_ms": latency_ms,
        }


# Session store for browser Live Camera streams
_SESSION_LOCK = threading.Lock()
_SESSIONS = {}
_SESSION_TTL_SEC = 180.0


def _prune_sessions(now):
    expired = [k for k, v in _SESSIONS.items() if now - v.last_updated > _SESSION_TTL_SEC]
    for k in expired:
        del _SESSIONS[k]


def analyze_live_frame(bgr_frame, session_id="default", reset=False):
    """Analyze a single webcam frame in the context of a session's temporal analyzer."""
    now = time.time()
    with _SESSION_LOCK:
        _prune_sessions(now)
        if reset or session_id not in _SESSIONS:
            _SESSIONS[session_id] = VideoActivityAnalyzer()
        analyzer = _SESSIONS[session_id]
    with analyzer._lock:
        return analyzer.process_frame(bgr_frame)


def decode_base64_image(data_url):
    """Decode a base64 / data-URL image string into a BGR ndarray."""
    if not data_url or not isinstance(data_url, str):
        raise ValueError("Missing image payload")
    encoded = data_url.split(",", 1)[1] if "," in data_url else data_url
    raw = base64.b64decode(encoded)
    if HAS_CV2:
        arr = np.frombuffer(raw, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Could not decode image bytes")
        return frame
    if Image is None:
        raise RuntimeError("Neither OpenCV nor Pillow is available to decode images.")
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        return np.asarray(img, dtype=np.uint8)[:, :, ::-1].copy()
    except Exception as exc:
        raise ValueError(f"Could not decode image bytes: {exc}")


def analyze_video_file(video_path, max_samples=60):
    """
    Open a real video file via OpenCV, sample frames across its duration,
    and classify human activity using optical flow and posture analysis.
    """
    if not HAS_CV2:
        raise ValueError(
            "Server-side video file decoding requires OpenCV. "
            "Use Live Camera → Test Video Live in your browser instead!"
        )
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Unable to open video file. Unsupported or corrupted video stream.")

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        if total_frames > 0:
            step = max(1, total_frames // max_samples)
        else:
            step = 2

        analyzer = VideoActivityAnalyzer(ema_alpha=0.5)
        frame_results = []
        idx = 0

        while len(frame_results) < max_samples:
            ret, frame = cap.read()
            if not ret:
                break
            if idx % step == 0:
                res = analyzer.process_frame(frame)
                timestamp_sec = round(idx / fps, 2) if fps > 0 else round(len(frame_results) * 0.25, 2)
                res["timestamp_sec"] = timestamp_sec
                frame_results.append(res)
            idx += 1

        if not frame_results:
            raise ValueError("Video contained no readable frames.")

        # Aggregate probabilities across frames where a person/motion was observed,
        # falling back to all frames if none matched.
        valid_results = [r for r in frame_results if r["activity"] != "NO_PERSON"]
        used = valid_results if valid_results else frame_results

        avg_probs = {
            act: round(float(np.mean([r["probabilities"].get(act, 0.0) for r in used])), 2)
            for act in ACTIVITIES
        }

        if not valid_results:
            dominant_activity = "NO_PERSON"
            dominant_conf = 0.0
        else:
            dominant_activity = max(avg_probs, key=avg_probs.get)
            dominant_conf = avg_probs[dominant_activity]

        # Build condensed activity timeline segments
        timeline = []
        for r in frame_results:
            act = r["activity"]
            ts = r["timestamp_sec"]
            if not timeline or timeline[-1]["activity"] != act:
                timeline.append({
                    "activity": act,
                    "icon": ACTIVITY_ICONS.get(act, "🏃"),
                    "start_sec": ts,
                    "end_sec": ts,
                    "peak_conf": r["confidence"],
                })
            else:
                timeline[-1]["end_sec"] = ts
                timeline[-1]["peak_conf"] = max(timeline[-1]["peak_conf"], r["confidence"])

        duration_sec = round(total_frames / fps, 2) if (total_frames > 0 and fps > 0) else (
            frame_results[-1]["timestamp_sec"] if frame_results else 0.0
        )
        avg_motion = round(float(np.mean([r["motion_score"] for r in frame_results])), 2)
        peak_motion = round(float(np.max([r["motion_score"] for r in frame_results])), 2)
        person_rate = round(
            100.0 * sum(1 for r in frame_results if r["person_detected"]) / len(frame_results), 1
        )

        return {
            "activity": dominant_activity,
            "confidence": round(dominant_conf, 2),
            "icon": ACTIVITY_ICONS.get(dominant_activity, "🏃"),
            "probabilities": avg_probs,
            "video_meta": {
                "duration_sec": duration_sec,
                "fps": round(fps, 2),
                "resolution": f"{width}x{height}",
                "total_frames": total_frames if total_frames > 0 else idx,
                "frames_analyzed": len(frame_results),
                "person_detected_pct": person_rate,
                "avg_motion": avg_motion,
                "peak_motion": peak_motion,
            },
            "timeline": timeline[:12],
        }
    finally:
        cap.release()
