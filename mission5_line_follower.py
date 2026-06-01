from dataclasses import dataclass
from collections import deque

from pysimverse import Drone
import cv2
import keyboard
import numpy as np
import time
import zmq


CONTROL_INTERVAL = 0.05
FORWARD_SPEED = 28
SEARCH_YAW_SPEED = 18
MAX_LEFT_RIGHT_SPEED = 35
MAX_YAW_SPEED = 35
ACCELERATION_STEP = 6
YAW_ACCELERATION_STEP = 5

ROI_TOP_RATIO = 0.48
ROI_BOTTOM_RATIO = 0.98
MIN_LINE_AREA = 700
MIN_LINE_ASPECT_RATIO = 1.8
LOST_LINE_TIMEOUT = 1.2

LINE_THRESHOLD = 80
ADAPTIVE_BLOCK_SIZE = 31
ADAPTIVE_C = 7

CENTER_KP = 48
CENTER_KD = 18
ANGLE_KP = 0.7
ANGLE_KD = 0.25


@dataclass
class LineInfo:
    center_x: int
    center_y: int
    angle: float
    area: float
    box: list


class PID:
    def __init__(self, kp, kd, output_limit):
        self.kp = kp
        self.kd = kd
        self.output_limit = output_limit
        self.previous_error = 0

    def update(self, error):
        derivative = error - self.previous_error
        self.previous_error = error
        output = (self.kp * error) + (self.kd * derivative)
        return clamp(output, -self.output_limit, self.output_limit)

    def reset(self):
        self.previous_error = 0


class LineFollower:
    def __init__(self):
        self.center_pid = PID(CENTER_KP, CENTER_KD, MAX_LEFT_RIGHT_SPEED)
        self.angle_pid = PID(ANGLE_KP, ANGLE_KD, MAX_YAW_SPEED)
        self.last_seen_time = 0
        self.last_line_direction = 1
        self.current_control = (0, 0, 0, 0)
        self.recent_centers = deque(maxlen=5)

    def get_control(self, line_info, frame_width, now):
        if line_info is None:
            return self.get_lost_line_control(now)

        self.last_seen_time = now
        center_error = (line_info.center_x - (frame_width / 2)) / (frame_width / 2)
        self.recent_centers.append(center_error)

        smoothed_center_error = sum(self.recent_centers) / len(self.recent_centers)
        if smoothed_center_error != 0:
            self.last_line_direction = 1 if smoothed_center_error > 0 else -1

        left_right = int(self.center_pid.update(smoothed_center_error))
        yaw = int(self.angle_pid.update(line_info.angle))

        return left_right, FORWARD_SPEED, 0, yaw

    def get_lost_line_control(self, now):
        self.center_pid.reset()
        self.angle_pid.reset()
        self.recent_centers.clear()

        if now - self.last_seen_time < LOST_LINE_TIMEOUT:
            return 0, 0, 0, 0

        search_yaw = SEARCH_YAW_SPEED * self.last_line_direction
        return 0, 0, 0, search_yaw

    def smooth_control(self, target_control):
        self.current_control = (
            move_toward(self.current_control[0], target_control[0], ACCELERATION_STEP),
            move_toward(self.current_control[1], target_control[1], ACCELERATION_STEP),
            move_toward(self.current_control[2], target_control[2], ACCELERATION_STEP),
            move_toward(self.current_control[3], target_control[3], YAW_ACCELERATION_STEP),
        )
        return self.current_control


def clamp(value, minimum, maximum):
    return max(minimum, min(maximum, value))


def move_toward(current, target, step):
    if current < target:
        return min(current + step, target)
    if current > target:
        return max(current - step, target)
    return current


def create_line_mask(frame):
    height, width, _ = frame.shape
    roi_top = int(height * ROI_TOP_RATIO)
    roi_bottom = int(height * ROI_BOTTOM_RATIO)
    roi = frame[roi_top:roi_bottom, :]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    _, fixed_mask = cv2.threshold(gray, LINE_THRESHOLD, 255, cv2.THRESH_BINARY_INV)
    adaptive_mask = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        ADAPTIVE_BLOCK_SIZE,
        ADAPTIVE_C,
    )
    mask = cv2.bitwise_or(fixed_mask, adaptive_mask)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    full_mask = cv2.copyMakeBorder(mask, roi_top, height - roi_bottom, 0, 0, cv2.BORDER_CONSTANT, value=0)
    return full_mask, roi_top, roi_bottom


def find_line(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < MIN_LINE_AREA:
            continue

        rect = cv2.minAreaRect(contour)
        (center_x, center_y), (width, height), raw_angle = rect
        short_side = min(width, height)
        long_side = max(width, height)

        if short_side <= 0:
            continue

        aspect_ratio = long_side / short_side
        if aspect_ratio < MIN_LINE_ASPECT_RATIO:
            continue

        angle = normalize_line_angle(raw_angle, width, height)
        box = cv2.boxPoints(rect).astype(int).tolist()
        candidates.append(LineInfo(int(center_x), int(center_y), angle, area, box))

    if not candidates:
        return None

    return max(candidates, key=lambda item: item.area)


def normalize_line_angle(raw_angle, width, height):
    angle = raw_angle
    if width < height:
        angle += 90

    while angle > 90:
        angle -= 180
    while angle < -90:
        angle += 180

    if angle > 45:
        angle -= 90
    elif angle < -45:
        angle += 90

    return angle


def draw_debug(frame, mask, line_info, target_control, roi_top, roi_bottom):
    height, width, _ = frame.shape
    frame_center_x = width // 2

    cv2.rectangle(frame, (0, roi_top), (width - 1, roi_bottom), (255, 255, 0), 2)
    cv2.line(frame, (frame_center_x, roi_top), (frame_center_x, height), (255, 0, 0), 2)

    if line_info is not None:
        box = np.array(line_info.box, dtype=np.int32)
        cv2.polylines(frame, [box], True, (0, 255, 0), 2)
        cv2.circle(frame, (line_info.center_x, line_info.center_y), 7, (0, 0, 255), -1)
        cv2.line(frame, (frame_center_x, line_info.center_y), (line_info.center_x, line_info.center_y), (0, 255, 255), 2)
        cv2.putText(frame, f"angle: {line_info.angle:.1f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    else:
        cv2.putText(frame, "LINE LOST", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

    cv2.putText(
        frame,
        f"control lr/fb/ud/yaw: {target_control}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )
    cv2.imshow("line mask", mask)


print("Mission 5 - PySimverse Line Follower")
print("Designed for a dark line on a lighter floor.")
print("Controls: automatic line following from drone camera.")
print("Space: hover")
print("Esc or X: land and exit")

drone = Drone()
follower = LineFollower()

try:
    drone.connect()
except zmq.ZMQError as error:
    if "Address in use" in str(error):
        print("Cannot connect: drone command port 5550 is already in use.")
        print("Close the other running Python drone script, then run this script again.")
    else:
        print(f"Cannot connect to the drone simulator: {error}")
    raise SystemExit(1)

time.sleep(1)
drone.streamon()
drone.take_off()
follower.last_seen_time = time.time()

try:
    while True:
        loop_start = time.time()
        frame, is_success = drone.get_frame()

        if frame is None or not is_success:
            print("Frame kosong")
            drone.send_rc_control(0, 0, 0, 0)
            time.sleep(CONTROL_INTERVAL)
            continue

        mask, roi_top, roi_bottom = create_line_mask(frame)
        line_info = find_line(mask)

        if keyboard.is_pressed("space"):
            target_control = (0, 0, 0, 0)
        else:
            target_control = follower.get_control(line_info, frame.shape[1], loop_start)

        current_control = follower.smooth_control(target_control)
        drone.send_rc_control(*current_control)

        draw_debug(frame, mask, line_info, current_control, roi_top, roi_bottom)
        cv2.imshow("mission 5 - line follower", frame)

        if keyboard.is_pressed("esc") or keyboard.is_pressed("x"):
            break

        if cv2.waitKey(1) & 0xFF in (27, ord("x")):
            break

        elapsed = time.time() - loop_start
        time.sleep(max(0, CONTROL_INTERVAL - elapsed))
finally:
    drone.send_rc_control(0, 0, 0, 0)
    drone.land()
    drone.streamoff()
    cv2.destroyAllWindows()
    time.sleep(1)
