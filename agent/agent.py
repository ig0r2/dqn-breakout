import random
from pathlib import Path
import numpy as np
import torch

from .model import DQN
from .experience_replay import ExperienceReplay


class Agent:
    def __init__(self, env, model_name="Breakout", load_checkpoint_name=None, eval_mode=False, buffer_size=300_000,
                 gamma=0.95, epsilon=1, epsilon_min=0.1, epsilon_min_reached=300_000, lr=2e-4):
        self.state_shape = env.observation_space.shape  # shape stanja (4, 84, 84)
        self.action_n = env.action_space.n  # broj akcija (4)

        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = (epsilon - epsilon_min) / epsilon_min_reached
        self.epsilon_min = epsilon_min

        self.eval_mode = eval_mode
        self.model_name = model_name

        self.save_dir = Path('./training/saved_models/')
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print("Using device:", self.device)

        self.network = DQN(self.state_shape, self.action_n).to(device=self.device)

        self.total_actions = 0  # broj odradjenih akcija

        if self.eval_mode:
            self.epsilon_min = 0.05
            self.epsilon = 0.05
        else:
            self.optimizer = torch.optim.RMSprop(self.network.parameters(), lr=lr)
            self.loss_fn = torch.nn.MSELoss()

            self.buffer = ExperienceReplay(capacity=buffer_size, state_shape=self.state_shape, device=self.device)

        if load_checkpoint_name:
            self.load(load_checkpoint_name)

    def store_in_buffer(self, state, action, reward, new_state, done):
        self.buffer.add(state, action, reward, new_state, done)

    def get_samples_from_buffer(self, batch_size):
        return self.buffer.sample(batch_size)

    def take_action(self, state):
        # exploration
        if random.random() < self.epsilon:
            action_idx = np.random.randint(self.action_n)
        # exploitation
        else:
            # ulaz - 4 frejma [F, H, W] -> normalizacija na [0-1] i dodaj batch dim
            state = torch.tensor(state, dtype=torch.float32, device=self.device).div_(255.0).unsqueeze(0)
            # Q vrednosti
            with torch.no_grad():
                action_values = self.network(state)
            # najbolja Q vrednost -> najbolja akcija
            action_idx = action_values.argmax(1).item()

        # smanjivanje epsilona
        if self.epsilon > self.epsilon_min:
            self.epsilon -= self.epsilon_decay
            self.epsilon = max([self.epsilon, self.epsilon_min])

        self.total_actions += 1
        return action_idx

    def update(self, batch_size):
        """Odradi Q-learning update mreze sa batch tranzicija"""
        # uzmi batch
        states, actions, rewards, new_states, dones = self.get_samples_from_buffer(batch_size)

        # procenjena vrednost Q(st,at)
        Q_values = self.network(states)  # Q(st)  [batch_size, action_n]
        output_Q = Q_values.gather(1, actions.unsqueeze(1)).squeeze(1)  # Q(st,at)

        with torch.no_grad():
            target_Q_next = self.network(new_states).max(1)[0]  # max[a'] Q(st+1,a')
        # ciljna vrednost - Q(st,at) = r + Y * max[a'] Q(st+1,a')
        target_Q = rewards + (1 - dones.float()) * self.gamma * target_Q_next

        # loss
        loss = self.loss_fn(output_Q, target_Q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()

    # save checkpoint
    def save(self):
        save_path = Path(self.save_dir) / f"{self.model_name}_{self.total_actions}.pth"
        torch.save({
            'network_state_dict': self.network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'total_actions': self.total_actions},
            save_path)
        print(f"Model saved to {save_path} at step {self.total_actions}")

    # load checkpoint
    def load(self, name):
        load_path = Path(self.save_dir) / f"{name}.pth"
        checkpoint = torch.load(load_path, map_location=self.device)

        self.network.load_state_dict(checkpoint['network_state_dict'])
        self.total_actions = checkpoint['total_actions']

        if self.eval_mode:
            self.network.eval()
        else:
            self.network.train()
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.epsilon = checkpoint['epsilon']

        print("Loaded checkpoint", load_path)
