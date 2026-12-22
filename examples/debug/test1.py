import pickle

# 替换成你的实际文件名
#file_path = "../demo_data/task1_lift_cube_sim_50_demos.pkl"
# file_path = "../demo_data/task2_pick_place_sim_50_demos.pkl"
#file_path = "../demo_data/task2_pick_place_sim_retry_demos.pkl"
file_path = "../demo_data/task2_milk_100_demos.pkl"


with open(file_path, "rb") as f:
    data = pickle.load(f)

print("Type:", type(data))
print("Number of transitions:", len(data))          # 所有episode的总步数之和
print("Keys of first transition:", data[0].keys())  # pkl文件中第一个episode的字典的键

# 方法2：同时获取每个 episode 的最后一步索引
episode_ends = [i for i, step in enumerate(data) if step['dones']]
print("episode 数:", len(episode_ends))
print("每个 episode 的最后一步索引:", episode_ends)

# 查看mc_return

# 提取所有 mc_returns
mc_returns = [step['mc_returns'] for step in data]
print("总数:", len(mc_returns))
print("第一个episode mc_returns:", mc_returns[:124])
print("第一个episode mc_returns:", mc_returns[124:208]) # 第一个episode的mc_return
print("第一个episode mc_returns:", mc_returns[208:258]) # 第一个episode的mc_return
# episode0 = data[0]
# print('-'*100)
# print('离线动作向量：')
# for i in range(0,80):
#     print('第{}步为:'.format(i),data[i]['actions'])  # 第七维夹爪确实是离散的1表示开，-1表示闭合
# print(episode0.keys())
# print(episode0['actions'])
# print(data[1]['actions'])

# 提取所有 mc_returns
# mc_returns = [step['embeddings'] for step in data]
# print("总数:", len(mc_returns))
# print("第一个episode mc_returns:", mc_returns[:62])
# print("第一个episode mc_returns:", mc_returns[62:116]) # 第一个episode的mc_return