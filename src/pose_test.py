"""
Human Activity Recognition - Human & Posture Detection Diagnostic
Verifies webcam human detection using OpenCV HOG, Haar cascades, and motion flow.
"""

import os
import sys
import cv2

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from video_har import VideoActivityAnalyzer


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Camera could not be opened.")
        return

    print("Camera started successfully!")
    print("Press Q to quit.")
    analyzer = VideoActivityAnalyzer()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Could not read camera frame.")
            break

        h, w = frame.shape[:2]
        res = analyzer.process_frame(frame)

        if res["person_detected"]:
            if res["person_box"]:
                px, py, pw, ph = res["person_box"]
                cv2.rectangle(
                    frame,
                    (int(px * w), int(py * h)),
                    (int((px + pw) * w), int((py + ph) * h)),
                    (0, 255, 0),
                    2,
                )
            if res["face_box"]:
                fx, fy, fw, fh = res["face_box"]
                cv2.rectangle(
                    frame,
                    (int(fx * w), int(fy * h)),
                    (int((fx + fw) * w), int((fy + fh) * h)),
                    (255, 255, 0),
                    2,
                )
            cv2.putText(
                frame,
                f"Human Detected ({res['detector_source']})",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )
        else:
            cv2.putText(
                frame,
                "No Human Detected",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
            )

        cv2.imshow("HAR Human & Posture Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Pose detection stopped.")


if __name__ == "__main__":
    main()
