from pathlib import Path
from datetime import datetime

from pysimverse import Drone
import cv2
import keyboard
import time
import zmq


SPEED = 50
YAW_SPEED = 35
ACCELERATION_STEP = 10
YAW_ACCELERATION_STEP = 5
CONTROL_INTERVAL = 0.05
CAPTURE_DIR = Path("captures")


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


def save_capture(frame):
    CAPTURE_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    file_path = CAPTURE_DIR / f"drone_capture_{timestamp}.jpg"
    cv2.imwrite(str(file_path), frame)
    print(f"Saved screenshot: {file_path}")


print("Keyboard Drone Control")
print("W/S: forward/backward")
print("A/D: left/right")
print("R/F: up/down")
print("Q/E: yaw left/right")
print("Z: capture screenshot")
print("Space: hover")
print("Esc or X: land and exit")

drone = Drone()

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

try:
    current_control = (0, 0, 0, 0)
    capture_key_was_pressed = False

    while True:
        frame, is_success = drone.get_frame()

        if frame is not None:
            cv2.imshow("drone footage", frame)
        else:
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
        if capture_key_is_pressed and not capture_key_was_pressed and frame is not None:
            save_capture(frame)
        capture_key_was_pressed = capture_key_is_pressed

        if cv2.waitKey(1) & 0xFF in (27, ord("x")):
            break

        time.sleep(CONTROL_INTERVAL)
finally:
    drone.send_rc_control(0, 0, 0, 0)
    drone.land()
    drone.streamoff()
    cv2.destroyAllWindows()
    time.sleep(1)
