from pathlib import Path
from datetime import datetime

from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pysimverse import Drone
import cv2
import keyboard
import mediapipe as mp
import time
import zmq


SPEED = 50
YAW_SPEED = 35
ACCELERATION_STEP = 10
YAW_ACCELERATION_STEP = 5
CONTROL_INTERVAL = 0.05
CAPTURE_DIR = Path("hand_gesture_captures")
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]


def create_hand_detector():
    if not MODEL_PATH.exists():
        print(f"Missing model file: {MODEL_PATH}")
        print("Place hand_landmarker.task in the models directory.")
        raise SystemExit(1)

    base_options = python.BaseOptions(model_asset_path=str(MODEL_PATH))
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=2,
    )
    return vision.HandLandmarker.create_from_options(options)


def get_keyboard_speed():
    left_right = 0
    forward_backward = 0
    up_down = 0
    yaw = 0

    if keyboard.is_pressed("w"):
        forward_backward = SPEED
    elif keyboard.is_pressed("s"):
        forward_backward = -SPEED

    if keyboard.is_pressed("a"):
        left_right = -SPEED
    elif keyboard.is_pressed("d"):
        left_right = SPEED

    if keyboard.is_pressed("r"):
        up_down = SPEED
    elif keyboard.is_pressed("f"):
        up_down = -SPEED

    if keyboard.is_pressed("q"):
        yaw = -YAW_SPEED
    elif keyboard.is_pressed("e"):
        yaw = YAW_SPEED

    return left_right, forward_backward, up_down, yaw


def move_toward(current, target, step):
    if current < target:
        return min(current + step, target)
    if current > target:
        return max(current - step, target)
    return current


def smooth_control(current_control, target_control):
    return (
        move_toward(current_control[0], target_control[0], ACCELERATION_STEP),
        move_toward(current_control[1], target_control[1], ACCELERATION_STEP),
        move_toward(current_control[2], target_control[2], ACCELERATION_STEP),
        move_toward(current_control[3], target_control[3], YAW_ACCELERATION_STEP),
    )


def draw_landmarks_on_image(rgb_image, detection_result):
    annotated_image = rgb_image.copy()
    height, width, _ = annotated_image.shape

    for hand_landmarks in detection_result.hand_landmarks:
        points = []
        for landmark in hand_landmarks:
            x = min(max(int(landmark.x * width), 0), width - 1)
            y = min(max(int(landmark.y * height), 0), height - 1)
            points.append((x, y))

        for start, end in HAND_CONNECTIONS:
            cv2.line(annotated_image, points[start], points[end], (0, 255, 0), 2)

        for point in points:
            cv2.circle(annotated_image, point, 4, (255, 0, 0), -1)

    return annotated_image


def detect_hands(frame, detector):
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    detection_result = detector.detect(image)
    annotated_rgb_image = draw_landmarks_on_image(image.numpy_view(), detection_result)
    return cv2.cvtColor(annotated_rgb_image, cv2.COLOR_RGB2BGR)


def save_capture(frame):
    CAPTURE_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    file_path = CAPTURE_DIR / f"hand_gesture_capture_{timestamp}.jpg"
    cv2.imwrite(str(file_path), frame)
    print(f"Saved screenshot: {file_path}")


print("Keyboard Drone Control With Hand Detection")
print("W/S: forward/backward")
print("A/D: left/right")
print("R/F: up/down")
print("Q/E: yaw left/right")
print("Z: capture screenshot")
print("Space: hover")
print("Esc or X: land and exit")

detector = create_hand_detector()
drone = Drone()

try:
    drone.connect()
except zmq.ZMQError as error:
    if "Address in use" in str(error):
        print("Cannot connect: drone command port 5550 is already in use.")
        print("Close the other running Python drone script, then run this script again.")
    else:
        print(f"Cannot connect to the drone simulator: {error}")
    detector.close()
    raise SystemExit(1)

time.sleep(1)
drone.streamon()
drone.take_off()

try:
    current_control = (0, 0, 0, 0)
    capture_key_was_pressed = False

    while True:
        frame, is_success = drone.get_frame()

        if frame is not None:
            annotated_frame = detect_hands(frame, detector)
            cv2.imshow("drone footage - hand detection", annotated_frame)
        else:
            annotated_frame = None
            print("Frame kosong")

        if keyboard.is_pressed("esc") or keyboard.is_pressed("x"):
            break

        if keyboard.is_pressed("space"):
            target_control = (0, 0, 0, 0)
        else:
            target_control = get_keyboard_speed()

        current_control = smooth_control(current_control, target_control)
        drone.send_rc_control(*current_control)

        capture_key_is_pressed = keyboard.is_pressed("z")
        if capture_key_is_pressed and not capture_key_was_pressed and annotated_frame is not None:
            save_capture(annotated_frame)
        capture_key_was_pressed = capture_key_is_pressed

        if cv2.waitKey(1) & 0xFF in (27, ord("x")):
            break

        time.sleep(CONTROL_INTERVAL)
finally:
    detector.close()
    drone.send_rc_control(0, 0, 0, 0)
    drone.land()
    drone.streamoff()
    cv2.destroyAllWindows()
    time.sleep(1)
