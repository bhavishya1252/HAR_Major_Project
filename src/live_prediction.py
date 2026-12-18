"""
Human Activity Recognition - Desktop Live Camera Recognition
Real-time webcam activity classification using OpenCV optical flow,
person/posture detection, and temporal CV classification.
"""

import sys
import os
import cv2

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from video_har import VideoActivityAnalyzer


def main():
    print("=" * 55)
    print("   HAR - Real-time Camera Activity Recognition (CV)")
    print("   Press 'q' in the camera window to exit")
    print("=" * 55)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        print("Tip: Ensure camera is plugged in and permissions are enabled.")
        return

    print("Camera initialized successfully. Streaming...")
    analyzer = VideoActivityAnalyzer()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to capture video frame.")
            break

        h, w = frame.shape[:2]
        res = analyzer.process_frame(frame)
        activity = res["activity"]
        conf = res["confidence"]
        motion_score = res["motion_score"]

        # Draw person bounding box
        if res["person_box"]:
            px, py, pw, ph = res["person_box"]
            x1, y1 = int(px * w), int(py * h)
            x2, y2 = int((px + pw) * w), int((py + ph) * h)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (56, 189, 248), 2)
            cv2.putText(
                frame,
                f"Person ({res['detector_source']})",
                (x1, max(125, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (56, 189, 248),
                1,
            )

        # Draw face box
        if res["face_box"]:
            fx, fy, fw, fh = res["face_box"]
            cv2.rectangle(
                frame,
                (int(fx * w), int(fy * h)),
                (int((fx + fw) * w), int((fy + fh) * h)),
                (234, 179, 8),
                2,
            )

        # Dark overlay bar at top
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 115), (15, 23, 42), -1)
        cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

        cv2.putText(
            frame,
            "HUMAN ACTIVITY RECOGNITION (CV LIVE ENGINE)",
            (20, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (56, 189, 248),
            2,
        )

        if activity == "NO_PERSON":
            color = (148, 163, 184)
            text = "STANDBY: No person detected"
        else:
            color = (34, 197, 94) if conf > 65 else (234, 179, 8)
            text = f"Activity: {activity}  ({conf:.1f}%)"

        cv2.putText(
            frame,
            text,
            (20, 66),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2,
        )

        aspect = res["telemetry"].get("aspect_ratio", 0.0)
        cv2.putText(
            frame,
            f"Motion: {motion_score:.1f} | Aspect: {aspect:.2f} | {res['latency_ms']}ms | 'q' quit",
            (20, 98),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (203, 213, 225),
            1,
        )

        cv2.imshow("HAR - Live Activity Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Camera stream closed.")


if __name__ == "__main__":
    main()
