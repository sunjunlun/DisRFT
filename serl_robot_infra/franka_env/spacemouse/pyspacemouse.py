# import pyspacemouse as _real
# from pyspacemouse import open, close

# def read_all():
#     """把 1.1.4 版本的 read() 包装成 ConRFT 需要的 read_all()"""
#     state = _real.read()
#     if state is None:
#         return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0]
#     # 返回格式：[x, y, z, roll, pitch, yaw, button_state]
#     return [state.x, state.y, state.z, state.roll, state.pitch, state.yaw, 0]


import pyspacemouse as _real
from pyspacemouse import open, close

def read_all():
    state = _real.read()
    if state is None:
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, [0, 0]]

    # 死区过滤：小于阈值的读数当 0 处理
    x = state.x if abs(state.x) > 0.15 else 0.0
    y = state.y if abs(state.y) > 0.15 else 0.0
    z = state.z if abs(state.z) > 0.15 else 0.0
    roll = state.roll if abs(state.roll) > 0.15 else 0.0
    pitch = state.pitch if abs(state.pitch) > 0.15 else 0.0
    yaw = state.yaw if abs(state.yaw) > 0.15 else 0.0

    # 按钮状态（左右键），默认 [0, 0]
    buttons = getattr(state, "buttons", [0, 0])

    return [x, y, z, roll, pitch, yaw, buttons]