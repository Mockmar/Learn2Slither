import torch
import torch.nn as nn
import torch.optim as optim
import random
from model import Model
import config
from collections import deque


class Agent:
    def __init__(self, game, path_model=None):
        self.game = game
        if path_model:
            self.model = Model.load_from_file(path_model)
        else:
            self.model = Model()
        self.target_model = Model()
        self.target_model.load_state_dict(self.model.state_dict())

        self.memory = deque(maxlen=config.MEMORY_SIZE)

        self.gamma = config.GAMMA
        self.batch_size = config.BATCH_SIZE
        self.optimizer = optim.Adam(self.model.parameters(),
                                    lr=config.LEARNING_RATE)
        self.loss_huber = nn.SmoothL1Loss(beta=1.0)

        self.epsilon = config.EPSILON_START
        self.epsilon_end = config.EPSILON_END
        self.epsilon_decay = config.EPSILON_DECAY

    def auto(self, flatten_state, train=True):
        direction = [config.UP, config.DOWN, config.LEFT, config.RIGHT]
        self.model.eval()
        if random.random() < self.epsilon and train:
            return random.choice(direction)
        else:
            with torch.no_grad():
                state_tensor = torch.tensor(flatten_state, dtype=torch.float32)
                if state_tensor.max() > 10 or state_tensor.min() < -10:
                    state_tensor = torch.clamp(state_tensor, -5, 5)
                q_values = self.model(state_tensor)
                action_idx = torch.argmax(q_values).item()
                return direction[action_idx]

    def update_epsilon(self):
        if self.epsilon > self.epsilon_end:
            self.epsilon *= self.epsilon_decay

    def optimize_model(self):
        if len(self.memory) < self.batch_size:
            return None
        self.model.train()
        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        states = torch.tensor(states, dtype=torch.float32)
        next_states = torch.tensor(next_states, dtype=torch.float32)
        actions = torch.tensor(actions, dtype=torch.long).unsqueeze(1)
        rewards = torch.tensor(rewards, dtype=torch.float32).unsqueeze(1)
        dones = torch.tensor(dones, dtype=torch.float32).unsqueeze(1)
        q_values = self.model(states).gather(1, actions)
        # equation de Bellman double DQN
        with torch.no_grad():
            self.target_model.eval()
            next_actions = self.model(next_states).argmax(1).unsqueeze(1)
            next_q_values = self.target_model(next_states).gather(1,
                                                                  next_actions)
            targets = rewards + self.gamma * next_q_values * (1 - dones)
        loss = self.loss_huber(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()
        return loss.item()
