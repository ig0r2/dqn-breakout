from agent import Agent
from environment import make_env

env = make_env(human=True)
agent = Agent(env=env, eval_mode=True, load_checkpoint_name='600k_600000')

episodes = 3
for episode in range(episodes):
    state, _ = env.reset()

    done = False
    while not done:
        action = agent.take_action(state)
        state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

env.close()
