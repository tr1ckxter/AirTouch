import pyautogui
import numpy as np
import cv2
import mediapipe as mp
import time

# ==============================
# MediaPipe Configuration
# ==============================

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ==============================
# Hand Skeleton Connections
# ==============================

connections = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 17), (5, 9), (9, 10), (10, 11),
    (11, 12), (9, 13), (13, 14), (14, 15),
    (15, 16), (13, 17), (17, 18),
    (18, 19), (19, 20)
]

# ==============================
# Camera Initialization
# ==============================

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Camera unavailable")
    exit()

# ==============================
# Screen Configuration
# ==============================

screen_width, screen_height = pyautogui.size()

print(f"Screen Resolution: {screen_width} x {screen_height}")

# ==============================
# Cursor Configuration
# ==============================

smoothing = 4

prev_x = screen_width / 2
prev_y = screen_height / 2

# Active region margins
margin_x = 100
margin_y = 120

# Mouse settings
pyautogui.PAUSE = 0
pyautogui.FAILSAFE = True

# Cursor disabled initially
cursor_enabled = True

# FPS calculation
previous_time = time.perf_counter()
last_timestamp = -1

# ==============================
# Main Processing Loop
# ==============================

with HandLandmarker.create_from_options(options) as detector:

    while True:

        success, frame = camera.read()

        if not success:
            print("Camera feed unavailable")
            break

        # Mirror camera feed
        frame = cv2.flip(frame, 1)

        height, width, _ = frame.shape

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # Generate increasing timestamps
        timestamp = max(
            int(time.monotonic() * 1000),
            last_timestamp + 1
        )

        last_timestamp = timestamp

        # Detect hand landmarks
        result = detector.detect_for_video(
            mp_image,
            timestamp
        )

        # ==============================
        # Draw Active Region
        # ==============================

        cv2.rectangle(
            frame,
            (margin_x, margin_y),
            (width - margin_x, height - margin_y),
            (255, 255, 0),
            2
        )

        # ==============================
        # Hand Detection
        # ==============================

        if result.hand_landmarks:

            hand = result.hand_landmarks[0]
            points = []

            # Convert normalized coordinates to pixels
            for landmark in hand:

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                points.append((x, y))

            # Draw hand skeleton
            for start, end in connections:

                cv2.line(
                    frame,
                    points[start],
                    points[end],
                    (0, 255, 0),
                    2
                )

            # Draw all landmarks
            for point in points:

                cv2.circle(
                    frame,
                    point,
                    5,
                    (255, 0, 255),
                    -1
                )

            # ==============================
            # Index Finger Tracking
            # ==============================

            index_x, index_y = points[8]

            cv2.circle(
                frame,
                (index_x, index_y),
                12,
                (0, 0, 255),
                -1
            )

            # ==============================
            # Coordinate Mapping
            # ==============================

            target_x = np.interp(
                index_x,
                (margin_x, width - margin_x),
                (5, screen_width - 6)
            )

            target_y = np.interp(
                index_y,
                (margin_y, height - margin_y),
                (5, screen_height - 6)
            )

            # ==============================
            # Cursor Smoothing
            # ==============================

            current_x = prev_x + (target_x - prev_x) / smoothing
            current_y = prev_y + (target_y - prev_y) / smoothing

            # ==============================
            # Mouse Movement
            # ==============================

            if cursor_enabled:

                pyautogui.moveTo(
                    int(current_x),
                    int(current_y)
                )

            prev_x = current_x
            prev_y = current_y

            # ==============================
            # Display Coordinates
            # ==============================

            cv2.putText(
                frame,
                f"X: {index_x} Y: {index_y}",
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "Hand Detected",
                (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        else:

            cv2.putText(
                frame,
                "No Hand Detected",
                (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

        # ==============================
        # FPS Calculation
        # ==============================

        current_time = time.perf_counter()

        fps = 1 / (current_time - previous_time)

        previous_time = current_time

        cv2.putText(
            frame,
            f"FPS: {int(fps)}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        # ==============================
        # Cursor Status
        # ==============================

        status = "ON" if cursor_enabled else "OFF"

        status_color = (
            (0, 255, 0) if cursor_enabled
            else (0, 0, 255)
        )

        cv2.putText(
            frame,
            f"Cursor: {status}",
            (20, height - 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            status_color,
            2
        )

        cv2.putText(
            frame,
            "C: Toggle Cursor | Q: Quit",
            (20, height - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        # ==============================
        # Display Window
        # ==============================

        cv2.imshow(
            "AirTouch - Cursor Control",
            frame
        )

        # ==============================
        # Keyboard Controls
        # ==============================

        key = cv2.waitKey(10) & 0xFF

        if key != 255:
            print("Key pressed:", key)

        if key in (ord("c"), ord("C"), 32):
            cursor_enabled = not cursor_enabled
            print("Cursor enabled:", cursor_enabled)

        elif key in (ord("q"), ord("Q"), 27):
            break

# ==============================
# Cleanup
# ==============================

camera.release()
cv2.destroyAllWindows()