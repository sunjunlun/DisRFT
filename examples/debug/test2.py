import pickle, numpy as np

d = pickle.load(open("/remote-home/iot_sunjunlun/my_project/conrft/conrft-main/examples/demo_data/task2_pick_place_sim_50_demos.pkl", "rb"))
mc = np.array([t["mc_returns"] for t in d], dtype=np.float64)
dones = np.array([bool(t["dones"]) for t in d])

print("transitions:", len(mc))
print("mc  min=%.4f  max=%.4f  mean=%.4f" % (mc.min(), mc.max(), mc.mean()))
print("frac < 0.2 :", float((mc < 0.2).mean()))
print("frac < 0.25:", float((mc < 0.25).mean()))

idx = np.flatnonzero(dones)
lens = np.diff(np.concatenate([[-1], idx]))
print("episode len  min=%d max=%d mean=%.1f" % (lens.min(), lens.max(), lens.mean()))