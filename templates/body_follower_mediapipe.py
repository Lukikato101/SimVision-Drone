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


MANUAL_SPEED = 50
FOLLOW_LEFT_RIGHT_SPEED = 35
FOLLOW_FORWARD_SPEED = 35
FOLLOW_UP_DOWN_SPEED = 30
YAW_SPEED = 35
ACCELERATION_STEP = 8
YAW_ACCELERATION_STEP = 5
CONTROL_INTERVAL = 0.05
CAPTURE_DIR = Path("body_follower_captures")
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "pose_landmarker.task"

CENTER_DEADZONE_RATIO = 0.22
HEIGHT_DEADZONE_RATIO = 0.18
TARGET_BODY_HEIGHT_RATIO = 0.55
MIN_LANDMARK_VISIBILITY = 0.45

POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12),
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
]


def create_pose_detector():
    if not MODEL_PATH.exists():
        print(f"Missing model file: {MODEL_PATH}")
        print("Place pose_landmarker.task in the models directory.")
        raise SystemExit(1)

    base_options = python.BaseOptions(model_asset_path=str(MODEL_PATH))
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.PoseLandmarker.create_from_options(options)


def get_keyboard_speed():
    left_right = 0
    forward_backward = 0
    up_down = 0
    yaw = 0

    if keyboard.is_pressed("w"):
        forward_backward = MANUAL_SPEED
    elif keyboard.is_pressed("s"):
        forward_backward = -MANUAL_SPEED

    if keyboard.is_pressed("a"):
        left_right = -MANUAL_SPEED
    elif keyboard.is_pressed("d"):
        left_right = MANUAL_SPEED

    if keyboard.is_pressed("r"):
        up_down = MANUAL_SPEED
    elif keyboard.is_pressed("f"):
        up_down = -MANUAL_SPEED

    if keyboard.is_pressed("q"):
        yaw = -YAW_SPEED
    elif keyboard.is_pressed("e"):
        yaw = YAW_SPEED

    return left_right, forward_backward, up_down, yaw


def is_manual_control_pressed():
    return any(keyboard.is_pressed(key) for key in ("w", "s", "a", "d", "r", "f", "q", "e"))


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


def visible_landmark_points(pose_landmarks, frame_width, frame_height):
    points = []
    for landmark in pose_landmarks:
        visibility = getattr(landmark, "visibility", 1.0)
        if visibility < MIN_LANDMARK_VISIBILITY:
            continue

        x = min(max(int(landmark.x * frame_width), 0), frame_width - 1)
        y = min(max(int(landmark.y * frame_height), 0), frame_height - 1)
        points.append((x, y))

    return points


def get_body_box(pose_landmarks, frame_width, frame_height):
    points = visible_landmark_points(pose_landmarks, frame_width, frame_height)
    if not points:
        return None

    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return min(xs), min(ys), max(xs), max(ys)


def get_follow_control(body_box, frame_width, frame_height):
    if body_box is None:
        return 0, 0, 0, 0

    left, top, right, bottom = body_box
    body_center_x = (left + right) // 2
    body_center_y = (top + bottom) // 2
    body_height_ratio = (bottom - top) / frame_height

    center_deadzone = int(frame_width * CENTER_DEADZONE_RATIO)
    center_left = (frame_width - center_deadzone) // 2
    center_right = center_left + center_deadzone

    height_deadzone = int(frame_height * HEIGHT_DEADZONE_RATIO)
    center_top = (frame_height - height_deadzone) // 2
    center_bottom = center_top + height_deadzone

    left_right = 0
    forward_backward = 0
    up_down = 0

    if body_center_x < center_left:
        left_right = -FOLLOW_LEFT_RIGHT_SPEED
    elif body_center_x > center_right:
        left_right = FOLLOW_LEFT_RIGHT_SPEED

    if body_center_y < center_top:
        up_down = FOLLOW_UP_DOWN_SPEED
    elif body_center_y > center_bottom:
        up_down = -FOLLOW_UP_DOWN_SPEED

    if body_height_ratio < TARGET_BODY_HEIGHT_RATIO - 0.08:
        forward_backward = FOLLOW_FORWARD_SPEED
    elif body_height_ratio > TARGET_BODY_HEIGHT_RATIO + 0.08:
        forward_backward = -FOLLOW_FORWARD_SPEED

    return left_right, forward_backward, up_down, 0


def draw_landmarks_on_image(rgb_image, detection_result):
    annotated_image = rgb_image.copy()
    height, width, _ = annotated_image.shape

    for pose_landmarks in detection_result.pose_landmarks:
        points = []
        for landmark in pose_landmarks:
            x = min(max(int(landmark.x * width), 0), width - 1)
            y = min(max(int(landmark.y * height), 0), height - 1)
            points.append((x, y))

        for start, end in POSE_CONNECTIONS:
            if start < len(points) and end < len(points):
                cv2.line(annotated_image, points[start], points[end], (0, 255, 0), 2)

        for point in points:
            cv2.circle(annotated_image, point, 4, (255, 0, 0), -1)

        body_box = get_body_box(pose_landmarks, width, height)
        if body_box is not None:
            left, top, right, bottom = body_box
            cv2.rectangle(annotated_image, (left, top), (right, bottom), (0, 255, 255), 2)

    return annotated_image


def draw_follow_zones(frame):
    height, width, _ = frame.shape
    center_deadzone = int(width * CENTER_DEADZONE_RATIO)
    center_left = (width - center_deadzone) // 2
    center_right = center_left + center_deadzone

    height_deadzone = int(height * HEIGHT_DEADZONE_RATIO)
    center_top = (height - height_deadzone) // 2
    center_bottom = center_top + height_deadzone

    cv2.rectangle(frame, (center_left, center_top), (center_right, center_bottom), (0, 255, 255), 2)
    cv2.putText(frame, "FOLLOW ZONE", (center_left + 10, center_top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)


def detect_body(frame, detector):
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    detection_result = detector.detect(image)
    annotated_rgb_image = draw_landmarks_on_image(image.numpy_view(), detection_result)
    annotated_frame = cv2.cvtColor(annotated_rgb_image, cv2.COLOR_RGB2BGR)
    draw_follow_zones(annotated_frame)
    return detection_result, annotated_frame


def get_first_body_box(detection_result, frame_width, frame_height):
    if not detection_result.pose_landmarks:
        return None
    return get_body_box(detection_result.pose_landmarks[0], frame_width, frame_height)


def save_capture(frame):
    CAPTURE_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    file_path = CAPTURE_DIR / f"body_follower_capture_{timestamp}.jpg"
    cv2.imwrite(str(file_path), frame)
    print(f"Saved screenshot: {file_path}")


print("Drone Body Follower With MediaPipe Pose")
print("Auto follow: drone follows the detected body center and distance.")
print("W/S: manual forward/backward override")
print("A/D: manual left/right override")
print("R/F: manual up/down override")
print("Q/E: manual yaw left/right override")
print("Z: capture screenshot")
print("Space: hover")
print("Esc or X: land and exit")

detector = create_pose_detector()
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
            detection_result, annotated_frame = detect_body(frame, detector)
            body_box = get_first_body_box(detection_result, frame.shape[1], frame.shape[0])
            cv2.imshow("drone footage - body follower", annotated_frame)
        else:
            annotated_frame = None
            body_box = None
            print("Frame kosong")

        if keyboard.is_pressed("esc") or keyboard.is_pressed("x"):
            break

        if keyboard.is_pressed("space"):
            target_control = (0, 0, 0, 0)
        elif is_manual_control_pressed():
            target_control = get_keyboard_speed()
        elif frame is not None:
            target_control = get_follow_control(body_box, frame.shape[1], frame.shape[0])
        else:
            target_control = (0, 0, 0, 0)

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
