import multiprocessing
import time
import numpy as np
from franka_env.spacemouse import pyspacemouse
from typing import Tuple


class SpaceMouseExpert:
    """
    This class provides an interface to the SpaceMouse.
    It continuously reads the SpaceMouse state and provides
    a "get_action" method to get the latest action and button state.
    """

    def __init__(self):
        pyspacemouse.open()

        # Manager to handle shared state between processes
        self.manager = multiprocessing.Manager()
        self.latest_data = self.manager.dict()
        self.latest_data["action"] = [0.0] * 6
        self.latest_data["buttons"] = [0, 0]

        # Start a process to continuously read the SpaceMouse state
        self.process = multiprocessing.Process(target=self._read_spacemouse)
        self.process.daemon = True
        self.process.start()

    def _read_spacemouse(self):
        while True:
            # read_all() 返回 [x, y, z, roll, pitch, yaw, buttons]
            state = pyspacemouse.read_all()
            action = [0.0] * 6
            buttons = [0, 0]

            if state is not None and len(state) == 7:
                x, y, z, roll, pitch, yaw, btn = state
                # 保持原来的映射：x/y 交换、符号翻转
                action = [-y, x, z, -roll, -pitch, -yaw]
                if isinstance(btn, (list, tuple)):
                    buttons = list(btn)[:2]

            # ------------------------------------------------------------------------------------- #
            # 这3行代码会在采集完示教样本后退出程序时报错，但不影响数据采集，为了避免报错，程序美观，可加个判断语句
            # self.latest_data["action"] = action
            # self.latest_data["buttons"] = buttons
            # time.sleep(0.01)   # 100Hz 采样，避免空转占满 CPU
            try:
                self.latest_data["action"] = action
                self.latest_data["buttons"] = buttons
            except (EOFError, ConnectionError, OSError):
                break            # Manager 已关闭：主程序退出，安静结束本进程
            time.sleep(0.01)   # 100Hz 采样，避免空转占满 CPU
            # ------------------------------------------------------------------------------------- #

    def get_action(self) -> Tuple[np.ndarray, list]:
        """Returns the latest action and button state of the SpaceMouse."""
        action = self.latest_data["action"]
        buttons = self.latest_data["buttons"]
        return np.array(action), buttons

    def close(self):
        self.process.terminate()