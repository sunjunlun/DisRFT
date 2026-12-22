CONFIG_MAPPING = {}

try:
    from experiments.task1_pick_banana.config import TrainConfig as PickBananaTrainConfig
    CONFIG_MAPPING["task1_pick_banana"] = PickBananaTrainConfig
except Exception:
    pass

try:
    from experiments.task1_lift_cube_sim.config import TrainConfig as LiftCubeSimTrainConfig
    CONFIG_MAPPING["task1_lift_cube_sim"] = LiftCubeSimTrainConfig
except Exception as _e:
    pass

try:
    from experiments.task2_pick_place_sim.config import TrainConfig as PickPlaceSimTrainConfig
    CONFIG_MAPPING["task2_pick_place_sim"] = PickPlaceSimTrainConfig
except Exception as _e:
    pass

try:
    from experiments.real_franka.config import TrainConfig as RealFrankaTrainConfig
    CONFIG_MAPPING["real_franka"] = RealFrankaTrainConfig
except Exception as _e:
    pass



