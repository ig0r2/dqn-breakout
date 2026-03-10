import gymnasium as gym


class FireOnLifeLoss(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.lives = 0
        self.fire_action = 1

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.lives = self.env.unwrapped.ale.lives()
        # Fire to start the game
        obs, _, _, _, info = self.env.step(self.fire_action)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        # Check if a life was lost
        current_lives = self.env.unwrapped.ale.lives()
        if current_lives < self.lives and not terminated:
            self.lives = current_lives
            # Fire to launch new ball
            obs, _, _, _, info = self.env.step(self.fire_action)

        return obs, reward, terminated, truncated, info
