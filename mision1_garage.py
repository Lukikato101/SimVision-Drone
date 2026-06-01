from pysimverse import Drone
import time

drone = Drone()
drone.connect()

try:
    drone.take_off()
    drone.move_forward(250)
    drone.move_right(260)
finally:
    drone.land()
    time.sleep(1)
