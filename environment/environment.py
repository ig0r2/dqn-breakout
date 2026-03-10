import gymnasium as gym
import gymnasium.wrappers as gym_wrap
import ale_py

from environment.wrappers import FireOnLifeLoss

gym.register_envs(ale_py)


def make_env(human=False):
    render_mode = "human" if human else "rgb_array"
    env = gym.make('ALE/Breakout-v5', render_mode=render_mode)
    # wrappers
    env = FireOnLifeLoss(env)  # ispaliti lopticu ako se izgubi zivot
    env = gym_wrap.GrayscaleObservation(env)  # rgb -> grayscale
    env = gym_wrap.ResizeObservation(env, shape=(84, 84))  # resize na 84x84
    env = gym_wrap.FrameStackObservation(env, stack_size=4)  # stackovati 4 stanja
    return env
