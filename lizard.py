import cv2
import mediapipe as mp
import socket
import struct
import time
import pyvirtualcam
from pyvirtualcam import PixelFormat

# ---------------- CONFIG ----------------
# UDP for lane polling (Unity <-> Python)
UDP_IP   = "127.0.0.1"
UDP_PORT = 9100

# Webcam config (REAL camera)
CAM_INDEX        = 0          # change this if needed
FRAME_W, FRAME_H = 1280, 720

# Mirror/swap view (selfie-style)
MIRROR_VIEW = True   # ✅ set True for mirrored view, False for raw camera

# Mediapipe / pose logic
MIN_VIS              = 0.4
USE_SHOULDER_CENTER  = True   # True: middle of shoulders; False: head (nose)

# Debug drawing on video
DRAW_GUIDE_LINES = True       # ✅ only 2 vertical lines to show 3 columns

# Virtual camera config
VCAM_WIDTH  = FRAME_W
VCAM_HEIGHT = FRAME_H
VCAM_FPS    = 30
# ----------------------------------------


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

    # ---------- Virtual camera ----------
    with pyvirtualcam.Camera(width=VCAM_WIDTH,
                             height=VCAM_HEIGHT,
                             fps=VCAM_FPS,
                             fmt=PixelFormat.RGB) as vcam:

        print(f"[pose_lane_to_vcam] Virtual camera started: {vcam.device}")

        mp_pose = mp.solutions.pose

        current_lane = 0  # -1 (left), 0 (mid), +1 (right)
        last_debug = 0.0

        with mp_pose.Pose(
            static_image_mode = False,
            model_complexity = 1,
            enable_segmentation = False,
            min_detection_confidence = 0.5,
            min_tracking_confidence = 0.5
        ) as pose:

            try:
                while True:
                    # ===== Read webcam frame =====
                    ret, frame = cap.read()
                    if not ret:
                        print("[pose_lane_to_vcam] WARNING: Failed to read frame.")
                        time.sleep(0.01)
                        continue

                    frame = cv2.resize(frame, (FRAME_W, FRAME_H))

                    # ✅ MIRROR HERE if requested (selfie-style)
                    if MIRROR_VIEW:
                        frame = cv2.flip(frame, 1)

                    # Mediapipe expects RGB
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = pose.process(rgb)

                    # ===== Compute lane from body center =====
                    center_x = None
                    new_lane = 0

                    if results.pose_landmarks:
                        lm = results.pose_landmarks.landmark

                        if USE_SHOULDER_CENTER:
                            # LEFT_SHOULDER = 11, RIGHT_SHOULDER = 12
                            left_sh = lm[11]
                            right_sh = lm[12]
                            if left_sh.visibility > MIN_VIS and right_sh.visibility > MIN_VIS:
                                center_x = (left_sh.x + right_sh.x) * 0.5
                        else:
                            # Use head (nose = 0) if you prefer
                            head = lm[0]
                            if head.visibility > MIN_VIS:
                                center_x = head.x

                        if center_x is not None:
                            # 0..1 → lanes (based on what you SEE on screen)
                            if center_x < 0.40:
                                new_lane = -1   # left
                            elif center_x > 0.60:
                                new_lane = 1    # right
                            else:
                                new_lane = 0    # middle

                    current_lane = new_lane

                    # ===== Draw ONLY two lane guide lines =====
                    if DRAW_GUIDE_LINES:
                        h, w, _ = frame.shape
                        # vertical borders at 40% and 60%
                        x_left  = int(0.40 * w)
                        x_right = int(0.60 * w)

                        # left divider
                        cv2.line(frame, (x_left, 0), (x_left, h), (0, 0, 255), 2)
                        # right divider
                        cv2.line(frame, (x_right, 0), (x_right, h), (0, 0, 255), 2)

                    # ===== UDP: respond to POLL from Unity =====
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

                    # Optional: debug print in console every 0.5s
                    now = time.time()
                    if now - last_debug > 0.5:
                        print(f"[pose_lane_to_vcam] lane={current_lane}, center_x={center_x}")
                        last_debug = now

                    # ===== Send frame to virtual camera =====
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    vcam.send(frame_rgb)
                    vcam.sleep_until_next_frame()

            except KeyboardInterrupt:
                print("\n[pose_lane_to_vcam] Stopped by user")

            finally:
                cap.release()
                print("[pose_lane_to_vcam] Camera released")


if __name__ == "__main__":
    main()
