from collections import deque
from pathlib import Path

from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pysimverse import Drone
import cv2
import keyboard
import mediapipe as mp
import time
import zmq


MODEL_PATH = Path(__file__).resolve().parent / "models" / "pose_landmarker.task"
CONTROL_INTERVAL = 0.05
MIN_LANDMARK_VISIBILITY = 0.45
MIN_BODY_HEIGHT = 0.05
JUMP_COOLDOWN_SECONDS = 0.7
HIP_RISE_THRESHOLD = 0.08
ANKLE_HIP_DISTANCE_DROP_THRESHOLD = 0.18
LANDING_DISTANCE_RECOVERY_THRESHOLD = 0.08

LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_ANKLE = 27
RIGHT_ANKLE = 28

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


class JumpDetector:
    def __init__(self):
        self.baseline_hip_y = None
        self.baseline_ankle_hip_distance = None
        self.previous_hip_y = None
        self.state = "grounded"
        self.jump_count = 0
        self.last_jump_time = 0
        self.recent_jump_frames = deque(maxlen=8)
        self.last_debug_text = "waiting for pose"

    def update(self, pose_landmarks, now):
        metrics = get_pose_jump_metrics(pose_landmarks)
        if metrics is None:
            self.recent_jump_frames.append(False)
            self.last_debug_text = "pose not clear"
            return False, self.state, self.jump_count

        hip_y = metrics["hip_y"]
        body_height = metrics["body_height"]
        ankle_hip_distance = metrics["ankle_hip_distance"]
        hip_velocity = 0 if self.previous_hip_y is None else self.previous_hip_y - hip_y
        self.previous_hip_y = hip_y

        if self.baseline_hip_y is None:
            self.baseline_hip_y = hip_y
            self.baseline_ankle_hip_distance = ankle_hip_distance
            self.last_debug_text = "calibrating baseline"
            self.recent_jump_frames.append(False)
            return False, self.state, self.jump_count

        hip_rise = (self.baseline_hip_y - hip_y) / body_height
        distance_drop = (self.baseline_ankle_hip_distance - ankle_hip_distance) / body_height
        upward_speed = hip_velocity / body_height

        is_takeoff = (
            hip_rise > HIP_RISE_THRESHOLD
            and distance_drop > ANKLE_HIP_DISTANCE_DROP_THRESHOLD
            and upward_speed > 0.01
        )
        has_landed = (
            hip_rise < HIP_RISE_THRESHOLD * 0.6
            and distance_drop < LANDING_DISTANCE_RECOVERY_THRESHOLD
        )
        cooldown_finished = now - self.last_jump_time > JUMP_COOLDOWN_SECONDS

        jump_started = False
        if self.state == "grounded":
            self.update_baseline(hip_y, ankle_hip_distance)
            if is_takeoff and cooldown_finished:
                self.state = "airborne"
                self.jump_count += 1
                self.last_jump_time = now
                jump_started = True
        elif has_landed:
            self.state = "grounded"

        self.last_debug_text = (
            f"hip rise: {hip_rise:.2f} | ankle-hip drop: {distance_drop:.2f}"
        )
        self.recent_jump_frames.append(jump_started or self.state == "airborne")
        return jump_started, self.state, self.jump_count

    def update_baseline(self, hip_y, ankle_hip_distance):
        self.baseline_hip_y = (self.baseline_hip_y * 0.95) + (hip_y * 0.05)
        self.baseline_ankle_hip_distance = (
            self.baseline_ankle_hip_distance * 0.95
        ) + (ankle_hip_distance * 0.05)

    def should_show_jump_label(self):
        return any(self.recent_jump_frames)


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


def landmark_is_visible(landmark):
    return getattr(landmark, "visibility", 1.0) >= MIN_LANDMARK_VISIBILITY


def average_landmark_y(pose_landmarks, landmark_indexes):
    visible_landmarks = [
        pose_landmarks[index]
        for index in landmark_indexes
        if index < len(pose_landmarks) and landmark_is_visible(pose_landmarks[index])
    ]
    if not visible_landmarks:
        return None
    return sum(landmark.y for landmark in visible_landmarks) / len(visible_landmarks)


def get_body_height(pose_landmarks):
    visible_y_values = [
        landmark.y
        for landmark in pose_landmarks
        if landmark_is_visible(landmark)
    ]
    if len(visible_y_values) < 6:
        return None
    return max(visible_y_values) - min(visible_y_values)


def get_pose_jump_metrics(pose_landmarks):
    hip_y = average_landmark_y(pose_landmarks, (LEFT_HIP, RIGHT_HIP))
    ankle_y = average_landmark_y(pose_landmarks, (LEFT_ANKLE, RIGHT_ANKLE))
    body_height = get_body_height(pose_landmarks)

    if hip_y is None or ankle_y is None or body_height is None or body_height <= MIN_BODY_HEIGHT:
        return None

    ankle_hip_distance = ankle_y - hip_y
    if ankle_hip_distance <= 0:
        return None

    return {
        "hip_y": hip_y,
        "ankle_y": ankle_y,
        "body_height": body_height,
        "ankle_hip_distance": ankle_hip_distance,
    }


def detect_pose(frame, detector):
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    return detector.detect(image)


def draw_pose(frame, detection_result):
    height, width, _ = frame.shape

    for pose_landmarks in detection_result.pose_landmarks:
        points = []
        for landmark in pose_landmarks:
            x = min(max(int(landmark.x * width), 0), width - 1)
            y = min(max(int(landmark.y * height), 0), height - 1)
            points.append((x, y))

        for start, end in POSE_CONNECTIONS:
            if start < len(points) and end < len(points):
                cv2.line(frame, points[start], points[end], (0, 255, 0), 2)

        for index, point in enumerate(points):
            color = (255, 0, 0)
            if index in (LEFT_HIP, RIGHT_HIP, LEFT_ANKLE, RIGHT_ANKLE):
                color = (0, 255, 255)
            cv2.circle(frame, point, 4, color, -1)


def draw_jump_status(frame, jump_started, state, jump_count, show_jump_label, debug_text):
    status_color = (0, 255, 0) if state == "grounded" else (0, 255, 255)
    cv2.putText(frame, f"State: {state}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_color, 2)
    cv2.putText(frame, f"Jumps: {jump_count}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.putText(frame, debug_text, (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    if jump_started or show_jump_label:
        cv2.putText(frame, "JUMP DETECTED", (20, 170), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)


print("Mission 4 - Body Jump Detection")
print("Stand normally for one second so the baseline can stabilize.")
print("Method: compare ankle height against hip height, normalized by body height.")
print("Jump vertically in the camera view.")
print("Esc or X: land and exit")

detector = create_pose_detector()
jump_detector = JumpDetector()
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
    while True:
        frame, is_success = drone.get_frame()

        if frame is None or not is_success:
            print("Frame kosong")
            time.sleep(CONTROL_INTERVAL)
            continue

        detection_result = detect_pose(frame, detector)
        jump_started = False
        state = jump_detector.state
        jump_count = jump_detector.jump_count

        if detection_result.pose_landmarks:
            jump_started, state, jump_count = jump_detector.update(detection_result.pose_landmarks[0], time.time())
            if jump_started:
                print(f"Jump detected. Total jumps: {jump_count}")

        drone.send_rc_control(0, 0, 0, 0)

        draw_pose(frame, detection_result)
        draw_jump_status(
            frame,
            jump_started,
            state,
            jump_count,
            jump_detector.should_show_jump_label(),
            jump_detector.last_debug_text,
        )
        cv2.imshow("mission 4 - body jump detection", frame)

        if keyboard.is_pressed("esc") or keyboard.is_pressed("x"):
            break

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
