from pathlib import Path

from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pysimverse import Drone
import cv2
import mediapipe as mp
import time
import zmq


CAMERA_INDEX = 0
MODEL_PATH = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"
DEADZONE_WIDTH_RATIO = 0.25
MOVE_SPEED = 45
ACCELERATION_STEP = 5
CONTROL_INTERVAL = 0.05


def create_hand_detector():
    if not MODEL_PATH.exists():
        print(f"Missing model file: {MODEL_PATH}")
        raise SystemExit(1)

    base_options = python.BaseOptions(model_asset_path=str(MODEL_PATH))
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
    )
    return vision.HandLandmarker.create_from_options(options)


def detect_hand(frame, detector):
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    return detector.detect(image)


def get_hand_center_x(detection_result, frame_width):
    if not detection_result.hand_landmarks:
        return None

    hand_landmarks = detection_result.hand_landmarks[0]
    average_x = sum(landmark.x for landmark in hand_landmarks) / len(hand_landmarks)
    return int(average_x * frame_width)


def get_direction(center_x, frame_width):
    deadzone_width = int(frame_width * DEADZONE_WIDTH_RATIO)
    deadzone_left = (frame_width - deadzone_width) // 2
    deadzone_right = deadzone_left + deadzone_width

    if center_x is None or deadzone_left <= center_x <= deadzone_right:
        return None
    if center_x < deadzone_left:
        return "left"
    return "right"


def get_drone_control(direction):
    if direction == "left":
        return -MOVE_SPEED, 0, 0, 0
    if direction == "right":
        return MOVE_SPEED, 0, 0, 0
    return 0, 0, 0, 0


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
        move_toward(current_control[3], target_control[3], ACCELERATION_STEP),
    )


def draw_zones(frame):
    height, width, _ = frame.shape
    deadzone_width = int(width * DEADZONE_WIDTH_RATIO)
    deadzone_left = (width - deadzone_width) // 2
    deadzone_right = deadzone_left + deadzone_width

    cv2.line(frame, (deadzone_left, 0), (deadzone_left, height), (0, 255, 255), 2)
    cv2.line(frame, (deadzone_right, 0), (deadzone_right, height), (0, 255, 255), 2)
    cv2.putText(frame, "LEFT", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, "DEADZONE", (deadzone_left + 10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.putText(frame, "RIGHT", (width - 130, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)


def draw_hand_center(frame, center_x):
    if center_x is None:
        return

    height, _, _ = frame.shape
    cv2.circle(frame, (center_x, height // 2), 10, (255, 0, 0), -1)
    cv2.line(frame, (center_x, 0), (center_x, height), (255, 0, 0), 2)


detector = create_hand_detector()
camera = cv2.VideoCapture(CAMERA_INDEX)
drone = Drone()

if not camera.isOpened():
    detector.close()
    print("Cannot open camera.")
    raise SystemExit(1)

try:
    drone.connect()
except zmq.ZMQError as error:
    camera.release()
    detector.close()
    if "Address in use" in str(error):
        print("Cannot connect: drone command port 5550 is already in use.")
        print("Close the other running Python drone script, then run this script again.")
    else:
        print(f"Cannot connect to the drone simulator: {error}")
    raise SystemExit(1)

time.sleep(1)
drone.take_off()

print("Move one hand left or right.")
print("Left zone: drone moves left.")
print("Right zone: drone moves right.")
print("Center deadzone or no hand: drone hovers.")
print("Press Esc or X to exit.")

last_direction = None
current_control = (0, 0, 0, 0)

try:
    while True:
        is_success, frame = camera.read()
        if not is_success:
            print("Cannot read camera frame.")
            break

        frame = cv2.flip(frame, 1)
        detection_result = detect_hand(frame, detector)
        center_x = get_hand_center_x(detection_result, frame.shape[1])
        direction = get_direction(center_x, frame.shape[1])

        if direction != last_direction:
            if direction is not None:
                print(direction)
            else:
                print("deadzone")
            last_direction = direction

        target_control = get_drone_control(direction)
        current_control = smooth_control(current_control, target_control)
        drone.send_rc_control(*current_control)

        draw_zones(frame)
        draw_hand_center(frame, center_x)
        cv2.imshow("mission 3 hand gesture", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("x")):
            break

        time.sleep(CONTROL_INTERVAL)
finally:
    drone.send_rc_control(0, 0, 0, 0)
    drone.land()
    detector.close()
    camera.release()
    cv2.destroyAllWindows()
    time.sleep(1)
