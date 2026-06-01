from pysimverse import Drone
import time
import cv2
import zmq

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

        if frame is not None and is_success:
            cv2.imshow("drone video stream", frame)
        else:
            print("Frame kosong")

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("x")):
            break
finally:
    drone.send_rc_control(0, 0, 0, 0)
    drone.land()
    drone.streamoff()
    cv2.destroyAllWindows()
    time.sleep(1)
