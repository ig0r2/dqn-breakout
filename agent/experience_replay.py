import numpy as np
import torch


class ExperienceReplay:
    """
    Expirence Replay bafer koji cuva tranzicije
    """

    def __init__(self, capacity, state_shape, device='cuda'):
        self.capacity = capacity
        self.device = device
        self.ptr = 0
        self.size = 0

        # next_state ce da bude isto sto i state u sledecoj tranziciji
        self.states = np.zeros((capacity, *state_shape), dtype=np.uint8)
        self.actions = np.zeros(capacity, dtype=np.uint8)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.bool_)

    def add(self, state, action, reward, next_state, done):
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.dones[self.ptr] = done

        self.ptr = (self.ptr + 1) % self.capacity
        self.states[self.ptr] = next_state

        self.size += 1

    def sample(self, batch_size):
        max_idx = min([self.size, self.capacity])
        indices = np.random.randint(0, max_idx, size=batch_size)

        next_indices = (indices + 1) % self.capacity

        # Convert to tensors and normalize states (0-255 -> 0-1)
        states = torch.from_numpy(self.states[indices]).float().div(255.0).to(self.device)
        actions = torch.from_numpy(self.actions[indices]).long().to(self.device)
        rewards = torch.from_numpy(self.rewards[indices]).float().to(self.device)
        next_states = torch.from_numpy(self.states[next_indices]).float().div(255.0).to(self.device)
        dones = torch.from_numpy(self.dones[indices]).float().to(self.device)

        return states, actions, rewards, next_states, dones

    def __len__(self):
        return self.size

    def print_memory_usage(self):
        # Calculate allocated memory
        states_mb = self.states.nbytes / (1024 ** 2)
        actions_mb = self.actions.nbytes / (1024 ** 2)
        rewards_mb = self.rewards.nbytes / (1024 ** 2)
        dones_mb = self.dones.nbytes / (1024 ** 2)

        total_mb = states_mb + actions_mb + rewards_mb + dones_mb

        print("-" * 30)
        print(f"Replay Buffer Memory Usage:")
        print(f"  States: {states_mb:.2f} MB")
        print(f"  Actions: {actions_mb:.2f} MB")
        print(f"  Rewards: {rewards_mb:.2f} MB")
        print(f"  Dones: {dones_mb:.2f} MB")
        print(f"  TOTAL: {total_mb / 1024:.2f} GB")
        print("-" * 30)
