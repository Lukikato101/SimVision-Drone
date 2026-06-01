from pysimverse import Drone
import time

drone = Drone()
drone.connect()

try:
    drone.take_off()

    # y axis movement examples
    # drone.move_down(20)
    # time.sleep(2)
    # drone.move_up(30)
    # time.sleep(2)

    # z axis movement examples
    # drone.move_left(20)
    # time.sleep(2)
    # drone.move_right(30)
    # time.sleep(2)

    # x axis movement examples
    # drone.move_forward(20)
    # time.sleep(2)
    # drone.move_backward(30)
    # time.sleep(2)

    drone.set_speed(50)
    drone.move_forward(50)
    time.sleep(3)
finally:
    drone.land()
    time.sleep(1)
