from torch.nn import Sequential, Linear, ReLU
from collections import deque
from torch.optim import Adam
import torch
import torch.nn as nn
import random
import numpy as np

class DQNAgent:

    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=5000)
        self.gamma = 0.99
        self.epsilon = 1.0
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.01
        self.learning_rate = 0.001
        
        # Create networks FIRST
        self.q_network = self.create_model()
        self.target_network = self.create_model()
        self.target_network.load_state_dict(self.q_network.state_dict())
        
        # THEN create optimizer
        self.optimizer = Adam(self.q_network.parameters(), lr=self.learning_rate)

        self.loss_fn = nn.MSELoss()
        self.batch_size = 64
        self.train_steps = 0
        self.update_frequency = 1000
        self.reward_history = deque(maxlen=100)



    def create_model(self):
        model = Sequential(
            Linear(self.state_size, 24),
            ReLU(),
            Linear(24, 24),
            ReLU(),
            Linear(24, self.action_size)
        )
        return model
    
    def act(self, state):
        if np.random.random() < self.epsilon:
            return random.randint(0, self.action_size - 1)
        state = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            q_values = self.q_network(state)
        return q_values.argmax().item()
    
    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))


                                      
    def train_model(self, batch_size=None):
        """Train the DQN model on a batch from replay buffer"""
        
        if batch_size is None:
            batch_size = self.batch_size
        
        if len(self.memory) < batch_size:
            return 0
        
        batch = random.sample(self.memory, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.FloatTensor(np.array(states))
        actions = torch.LongTensor(np.array(actions))
        rewards = torch.FloatTensor(np.array(rewards))
        next_states = torch.FloatTensor(np.array(next_states))
        dones = torch.FloatTensor(np.array(dones))

        q_values = self.q_network(states)
        q_values = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q_values = self.target_network(next_states).max(1)[0]
            target_q_values = rewards + (1 - dones) * self.gamma * next_q_values

        loss = self.loss_fn(q_values, target_q_values)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)
        self.optimizer.step()

        self.reward_history.append(rewards.mean().item())
        self.train_steps += 1
        
        if self.train_steps % self.update_frequency == 0:
            self.update_target_network()
        
        return loss.item()

    def update_target_network(self):
        """Sync target network weights with Q-network"""
        self.target_network.load_state_dict(self.q_network.state_dict())

    def decay_epsilon(self):
        """Reduce exploration rate (call once per episode)"""
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def get_avg_reward(self):
        """Get average reward from recent experiences"""
        if len(self.reward_history) == 0:
            return 0
        return sum(self.reward_history) / len(self.reward_history)

