import sys
from tqdm import tqdm
from agent import Agent
from environment import make_env
from utils.csv_utils import save_to_csv

checkpoints = [
    '600k_50000',
    '600k_100000',
    '600k_150000',
    '600k_200000',
    '600k_250000',
    '600k_300000',
    '600k_350000',
    '600k_400000',
    '600k_450000',
    '600k_500000',
    '600k_550000',
    '600k_600000',
    '600k_650000',
    '600k_700000',
    '600k_750000',
    '600k_800000',
    '600k_850000',
    '600k_900000',
    '600k_950000',
    '600k_1000000',
    '600k_1050000',
    '600k_1100000',
    '600k_1150000',
    '600k_1200000',
]
csv_path = 'training/evaluation_600k.csv'
episodes = 10

env = make_env()

for checkpoint in checkpoints:
    print('-' * 30)
    print(checkpoint)
    agent = Agent(env=env, eval_mode=True, load_checkpoint_name=checkpoint)

    timestep = agent.total_actions
    total_reward = 0
    pbar = tqdm(range(1, episodes + 1), desc=f'Evaluation', file=sys.stdout)
    for episode in pbar:
        state, _ = env.reset()

        done = False
        while not done:
            action = agent.take_action(state)
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward

        pbar.set_postfix({"Reward": total_reward / episode})

    env.close()

    print(f"Average Episode Reward: {total_reward / episode:.2f}")
    save_to_csv({
        'timestep': timestep,
        'reward': f"{total_reward / episode:.2f}"
    }, csv_path)
