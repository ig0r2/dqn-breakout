from agent import Agent
from environment import make_env
from utils.trainer import Trainer

env = make_env()
agent = Agent(env=env, model_name="600k", load_checkpoint_name=None,
              buffer_size=600_000, epsilon_min_reached=600_000, lr=2e-4)

Trainer(env, agent, steps=1_200_000).train()
