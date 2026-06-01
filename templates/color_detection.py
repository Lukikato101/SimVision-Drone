from pysimverse import Drone
import cv2
import time
import zmq


MIN_AREA = 500

LOWER_GREEN = (35, 80, 80)
UPPER_GREEN = (85, 255, 255)


def detect_green(frame):
    hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    green_mask = cv2.inRange(hsv_frame, LOWER_GREEN, UPPER_GREEN)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_OPEN, kernel)
    green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(green_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < MIN_AREA:
            continue

        x, y, width, height = cv2.boundingRect(contour)
        center_x = x + width // 2
        center_y = y + height // 2

        cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 255, 0), 2)
        cv2.circle(frame, (center_x, center_y), 5, (0, 0, 255), -1)
        cv2.putText(
            frame,
            "GREEN",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

    green_result = cv2.bitwise_and(frame, frame, mask=green_mask)
    return frame, green_mask, green_result


print("Drone Green Color Detection")
print("Press Esc or X to exit.")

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
    while True:
        frame, is_success = drone.get_frame()
        if frame is None or not is_success:
            print("Frame kosong")
            time.sleep(0.05)
            continue

        frame, green_mask, green_result = detect_green(frame)
        cv2.imshow("green detection", frame)
        cv2.imshow("green mask", green_mask)
        cv2.imshow("green only", green_result)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("x")):
            break
finally:
    drone.send_rc_control(0, 0, 0, 0)
    drone.land()
    drone.streamoff()
    cv2.destroyAllWindows()
    time.sleep(1)
