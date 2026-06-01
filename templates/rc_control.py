from pysimverse import Drone
import time

drone = Drone()
drone.connect()
try:
    drone.take_off()

    left_right = 0
    forward_backward = 50
    up_down = 0
    yaw = 0
    duration_seconds = 3
    start_time = time.time()

    while time.time() - start_time < duration_seconds:
        drone.send_rc_control(
            left_right,
            forward_backward,
            up_down,
            yaw,
        )
        time.sleep(0.05)
finally:
    drone.send_rc_control(0, 0, 0, 0)
    drone.land()
    time.sleep(1)
