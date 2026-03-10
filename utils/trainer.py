from pathlib import Path
import numpy as np

from utils.csv_utils import save_to_csv


class Trainer:
    def __init__(self, env, agent, batch_size=32, steps=3000):
        self.env = env
        self.agent = agent
        self.batch_size = batch_size
        self.timesteps = steps  # ukupan broj koraka

        self.timestep = self.agent.total_actions  # trenutni broj koraka
        self.episode = 0

        self.when2save = 50_000  # kada sacuvati checkpoint (timesteps)

        self.log_path = Path('training/logs') / f'{agent.model_name}.csv'
        self.agent.buffer.print_memory_usage()

    def train(self):
        while self.timestep <= self.timesteps:
            # za log
            episode_reward = 0
            loss_list = []

            # zapocni novu epizodu
            self.episode += 1
            state, _ = self.env.reset()
            print("Episode:", self.episode)

            done = False
            while not done:
                self.timestep += 1

                # Izaberi akciju
                action = self.agent.take_action(state)
                # Izvrši akciju at u okruženju i dobij nagradu rt i sledece stanje st+1
                new_state, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated  # kraj epizode?
                # Sacuvaj tranziciju (st, at, rt, st+1) u D
                self.agent.store_in_buffer(state, action, reward, new_state, done)
                # Updejtuj mrezu
                loss = self.agent.update(self.batch_size)
                loss_list.append(loss)

                state = new_state  # Predji na sledece stanje
                episode_reward += reward  # za print i log
                # Sacuvaj checkpoint
                if self.timestep % self.when2save == 0:
                    self.agent.save()

            episode_loss = np.mean(loss_list)
            print(f"Episode reward: {episode_reward}")
            print(f"Episode loss: {episode_loss:.6f}")
            print(f"Epsilon: {self.agent.epsilon:.6f}")
            print("Timestep:", self.timestep)
            print("-" * 30)
            save_to_csv({
                'episode': self.episode,
                'timestemp': self.timestep,
                'reward': episode_reward,
                'loss': f"{episode_loss:.6f}",
                'epsilon': f"{self.agent.epsilon:.6f}"
            }, self.log_path)

        self.agent.save()
        self.env.close()
