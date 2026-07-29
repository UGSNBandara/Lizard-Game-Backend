import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

import socket
import struct
import time
import pyvirtualcam
from pyvirtualcam import PixelFormat

# ---------------- CONFIG ----------------
UDP_IP   = "127.0.0.1"
UDP_PORT = 9100

CAM_INDEX        = 0
FRAME_W, FRAME_H = 1280, 720

MIRROR_VIEW = True

MIN_VIS              = 0.4
USE_SHOULDER_CENTER  = True

DRAW_GUIDE_LINES = True

VCAM_WIDTH  = FRAME_W
VCAM_HEIGHT = FRAME_H
VCAM_FPS    = 30

MODEL_PATH = "pose_landmarker_full.task"   # downloaded file
# ----------------------------------------


def vis_ok(lm, min_vis: float) -> bool:
    """Some builds may not provide visibility reliably; treat missing as OK."""
    v = getattr(lm, "visibility", None)
    if v is None:
        return True
    return v >= min_vis


def main():
    # ---------- UDP socket ----------
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((UDP_IP, UDP_PORT))
    sock.setblocking(False)
    print(f"[pose_lane_to_vcam] Listening for UDP on {UDP_IP}:{UDP_PORT}")

    # ---------- Real webcam ----------
    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

    if not cap.isOpened():
        print("[pose_lane_to_vcam] ERROR: Cannot open camera. "
              "Try changing CAM_INDEX or checking your webcam.")
        return

    print(f"[pose_lane_to_vcam] Opened real webcam index {CAM_INDEX}")

    # ---------- MediaPipe Tasks PoseLandmarker ----------
    try:
        base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
        options = mp_vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_poses=1
        )
        landmarker = mp_vision.PoseLandmarker.create_from_options(options)
    except Exception as e:
        print(f"[pose_lane_to_vcam] ERROR: Failed to init PoseLandmarker: {e}")
        print("[pose_lane_to_vcam] Make sure pose_landmarker_full.task is in the same folder as lizard.py")
        return

    # ---------- Virtual camera ----------
    with pyvirtualcam.Camera(width=VCAM_WIDTH,
                             height=VCAM_HEIGHT,
                             fps=VCAM_FPS,
                             fmt=PixelFormat.RGB) as vcam:

        print(f"[pose_lane_to_vcam] Virtual camera started: {vcam.device}")

        current_lane = 0
        last_debug = 0.0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("[pose_lane_to_vcam] WARNING: Failed to read frame.")
                    time.sleep(0.01)
                    continue

                frame = cv2.resize(frame, (FRAME_W, FRAME_H))

                if MIRROR_VIEW:
                    frame = cv2.flip(frame, 1)

                # RGB for mediapipe
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # MediaPipe Image + timestamp for VIDEO mode
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp_ms = int(time.time() * 1000)

                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                center_x = None
                new_lane = 0

                # result.pose_landmarks: list[ list[NormalizedLandmark] ]
                if result.pose_landmarks:
                    lm = result.pose_landmarks[0]

                    if USE_SHOULDER_CENTER:
                        left_sh = lm[11]
                        right_sh = lm[12]
                        if vis_ok(left_sh, MIN_VIS) and vis_ok(right_sh, MIN_VIS):
                            center_x = (left_sh.x + right_sh.x) * 0.5
                    else:
                        head = lm[0]
                        if vis_ok(head, MIN_VIS):
                            center_x = head.x

                    if center_x is not None:
                        if center_x < 0.40:
                            new_lane = -1
                        elif center_x > 0.60:
                            new_lane = 1
                        else:
                            new_lane = 0

                current_lane = new_lane

                # Draw lane guide lines
                if DRAW_GUIDE_LINES:
                    h, w, _ = frame.shape
                    x_left = int(0.40 * w)
                    x_right = int(0.60 * w)
                    cv2.line(frame, (x_left, 0), (x_left, h), (0, 0, 255), 2)
                    cv2.line(frame, (x_right, 0), (x_right, h), (0, 0, 255), 2)

                # UDP: respond to Unity polls
                while True:
                    try:
                        data, addr = sock.recvfrom(1024)
                    except BlockingIOError:
                        break

                    if not data:
                        break

                    if data.startswith(b"POLL"):
                        lane_bytes = struct.pack("<i", int(current_lane))
                        sock.sendto(lane_bytes, addr)
                    elif data.startswith(b"HELLO"):
                        sock.sendto(b"OK", addr)

                now = time.time()
                if now - last_debug > 0.5:
                    print(f"[pose_lane_to_vcam] lane={current_lane}, center_x={center_x}")
                    last_debug = now

                # send to virtual cam
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                vcam.send(frame_rgb)
                vcam.sleep_until_next_frame()

        except KeyboardInterrupt:
            print("\n[pose_lane_to_vcam] Stopped by user")

        finally:
            cap.release()
            try:
                landmarker.close()
            except Exception:
                pass
            print("[pose_lane_to_vcam] Camera released")


if __name__ == "__main__":
    main()