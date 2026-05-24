# DQN (Deep Q-Network) Training for LunarLander

A complete implementation of Deep Q-Network (DQN) reinforcement learning algorithm trained on the LunarLander environment from OpenAI Gymnasium.

## Overview

This project implements a fully functional DQN agent that learns to land a spacecraft on the moon using reinforcement learning. The agent starts with random actions and gradually learns an optimal landing strategy through interaction with the environment and neural network training.

**Status:** Open Source - MIT License

---

## Model Architecture

### Neural Network Design

The DQN agent uses a fully-connected deep neural network with the following architecture:

```
Input Layer (State Size: 8)
    ↓
Hidden Layer 1: 24 neurons + ReLU activation
    ↓
Hidden Layer 2: 24 neurons + ReLU activation
    ↓
Output Layer: 4 neurons (Q-values for each action)
```

### Architecture Details

| Component | Specification |
|-----------|---------------|
| **Input Size** | 8 (state dimensions: x, y, vx, vy, angle, angular_velocity, leg1_contact, leg2_contact) |
| **Hidden Layer 1** | 24 neurons with ReLU activation |
| **Hidden Layer 2** | 24 neurons with ReLU activation |
| **Output Size** | 4 (Q-values for actions: do nothing, left engine, main engine, right engine) |
| **Activation** | ReLU (hidden layers), Linear (output) |

### Why This Architecture?

- **Two hidden layers**: Sufficient capacity to learn complex state-action relationships without overfitting
- **24 neurons**: Good balance between model complexity and training speed
- **ReLU activation**: Allows non-linear learning while being computationally efficient
- **Linear output**: Q-values can be any number (negative or positive)

---

## DQN Algorithm Components

### 1. **Q-Network & Target Network**
- **Q-Network**: Updated every training step, learns current policy
- **Target Network**: Updated every 1000 training steps, provides stable Q-value targets
- This prevents the "moving target" problem and stabilizes learning

### 2. **Experience Replay Buffer**
- **Size**: 5000 experiences
- **Purpose**: Stores (state, action, reward, next_state, done) tuples
- **Benefit**: Breaks correlation between experiences, enables batch training
- **Sample Strategy**: Random uniform sampling from buffer

### 3. **Epsilon-Greedy Exploration**
- **Initial epsilon**: 1.0 (100% random)
- **Final epsilon**: 0.01 (1% random)
- **Decay rate**: 0.995 per episode
- **Strategy**: 
  - With probability epsilon: take random action (explore)
  - Otherwise: take best known action (exploit)

### 4. **Training Details**
- **Batch Size**: 64 experiences per training step
- **Loss Function**: Mean Squared Error (MSE)
- **Optimizer**: Adam with learning rate 0.001
- **Discount Factor (Gamma)**: 0.99 (values future rewards significantly)
- **Gradient Clipping**: Max norm 1.0 (prevents exploding gradients)

---

## Environment

### LunarLander-v2 Specifications

**Objective:** Land a spacecraft on the moon safely

**State Space (8 dimensions):**
- x position
- y position
- x velocity
- y velocity
- angle
- angular velocity
- left leg contact (0 or 1)
- right leg contact (0 or 1)

**Action Space (4 discrete actions):**
- 0: Do nothing
- 1: Fire left engine
- 2: Fire main engine
- 3: Fire right engine

**Rewards:**
- +100 for landing successfully
- -1 for each timestep (encourages quick landing)
- -100 for crashing
- +100 bonus for landing with both legs stable

**Episode Termination:**
- Lander touches ground (success or failure)
- Lander exceeds bounds
- Max 1000 steps reached

---

## Getting Started

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd DQN_training

# Install dependencies
pip install -r requirements.txt
```

### Requirements

```
gymnasium>=0.28.0
torch>=2.0.0
numpy>=1.24.0
```

### Quick Start

```bash
# Run interactive menu
python EnvironmentTest.py

# Choose:
# 1 - Train a new model
# 2 - Evaluate trained model
# 3 - Train and then evaluate
```

---

## Usage

### Training the Agent

```bash
python EnvironmentTest.py
# Select option 1
```

**Output during training:**
```
Starting DQN Training on LunarLander-v2
==================================================
State size: 8
Action size: 4
New best reward: -150.23
Episode 50/500 | Avg Reward (50 ep): -145.32 | Epsilon: 0.9700
Episode 100/500 | Avg Reward (50 ep): -120.45 | Epsilon: 0.9410
Episode 150/500 | Avg Reward (50 ep): 50.12 | Epsilon: 0.9132
...
Training Complete!
```

**Features:**
- Shows progress every 50 episodes
- Renders agent performance every 50 episodes (visual feedback)
- Automatically saves best model
- Tracks rewards and epsilon decay

### Evaluating the Agent

```bash
python EnvironmentTest.py
# Select option 2
```

**Output:**
```
Testing DQN Agent on LunarLander-v2
==================================================
Loaded trained model from dqn_lunarlander.pth

Episode 1 / 5
  Reward: 200.45
Episode 2 / 5
  Reward: 185.23
...
Evaluation Complete!
Average Reward: 192.34
Max Reward: 200.45
Min Reward: 175.12
```

**Features:**
- Loads previously trained model
- Runs 5 test episodes with visual rendering
- Shows reward for each episode
- Calculates average, max, and min rewards

### Training & Evaluating

```bash
python EnvironmentTest.py
# Select option 3
```

This runs training first, then automatically evaluates the trained model.

---

## Project Structure

```
DQN_training/
├── README.md                           # This file
├── EnvironmentTest.py                  # Main training and evaluation script
├── requirements.txt                    # Python dependencies
├── dqn_lunarlander.pth                 # Trained model (saved after training)
│
├── DQN_funcions/
│   ├── __init__.py
│   ├── DQNAgent.py                     # DQN Agent implementation
│   └── util.py                         # Utility functions
│
└── DQN_GUIDE.md                        # Comprehensive beginner's guide
```

---

## Training Performance

### Expected Results

The agent typically achieves:
- **First 100 episodes**: Random behavior, rewards -200 to -50
- **Episodes 100-300**: Learning phase, rewards -50 to 100
- **Episodes 300-500**: Convergence, rewards 100 to 200+

### Sample Training Curve
```
Reward
  200 |                    ___________
  150 |                 __/
  100 |              __/
   50 |          ____/
    0 |     _____/
  -50 |  __/
 -100 | /
      |___________________ Episodes
       0   100  200  300  400  500
```

---

## Key Features

✅ **Complete Implementation**
- Fully functional DQN with all components
- No external RL libraries required (uses PyTorch directly)
- Production-ready code with error handling

✅ **Educational Value**
- Clear, well-commented code
- Comprehensive architecture documentation
- Step-by-step training visualization

✅ **Easy to Extend**
- Modular design for adding improvements
- Simple to change hyperparameters
- Can be adapted to other Gymnasium environments

✅ **Visualization**
- Real-time rendering during training (every 50 episodes)
- Full evaluation with visual feedback
- Progress tracking and statistics

---

## Understanding the Algorithm

### How DQN Works

1. **Agent observes state** from environment
2. **Agent selects action** using epsilon-greedy policy
3. **Environment returns** reward and next state
4. **Experience stored** in replay buffer
5. **Sample batch** from replay buffer
6. **Calculate target Q-value**: `Q_target = reward + gamma * max(Q(next_state))`
7. **Calculate loss**: MSE between predicted and target Q-values
8. **Update weights** using backpropagation
9. **Periodically update** target network for stability

### Q-Learning Equation

```
Q(s,a) = r + γ * max(Q(s',a'))

Where:
  Q(s,a) = Quality of action a in state s
  r = Immediate reward
  γ = Discount factor (0.99)
  s' = Next state
  a' = Next action
```

---

## Hyperparameters

All hyperparameters are defined in `DQNAgent.__init__()`:

```python
self.gamma = 0.99              # Discount factor
self.epsilon = 1.0             # Initial exploration rate
self.epsilon_decay = 0.995     # Decay per episode
self.epsilon_min = 0.01        # Minimum exploration rate
self.learning_rate = 0.001     # Optimizer learning rate
self.batch_size = 64           # Training batch size
self.update_frequency = 1000   # Target network update steps
```

### Tuning Tips

- **Lower epsilon_decay**: More exploration (slower convergence)
- **Higher learning_rate**: Faster learning (risking instability)
- **Larger batch_size**: Smoother gradients (slower training)
- **Higher gamma**: Values future rewards more

---

## Common Issues & Solutions

### Issue: Model not learning (rewards stay low)
**Solution**: Increase training episodes or adjust learning rate

### Issue: Unstable training (high variance)
**Solution**: Reduce learning rate or increase replay buffer size

### Issue: Training too slow
**Solution**: Disable rendering during training or reduce MAX_STEPS

### Issue: Model overfitting to training
**Solution**: Keep epsilon_min higher (more exploration during eval)

---

## File Descriptions

### `DQNAgent.py`
Contains the `DQNAgent` class with:
- Neural network creation (`create_model()`)
- Action selection (`act()`)
- Experience storage (`remember()`)
- Model training (`train_model()`)
- Target network updates (`update_target_network()`)
- Epsilon decay (`decay_epsilon()`)

### `EnvironmentTest.py`
Main script with:
- `train_agent()`: Training loop
- `evaluate_agent()`: Evaluation loop
- `render_episode()`: Visualization helper
- Interactive menu for user selection

### `DQN_GUIDE.md`
Comprehensive beginner's guide covering:
- DQN concepts and theory
- Step-by-step implementation guide
- Common pitfalls and solutions
- Architecture recommendations

---

## Contributing

This project is open source and welcomes contributions!

**Possible improvements:**
- Double DQN for better stability
- Prioritized Experience Replay
- Dueling DQN architecture
- Support for different environments
- Performance optimization
- Additional documentation

To contribute:
1. Fork the repository
2. Create a feature branch
3. Make your improvements
4. Submit a pull request

---

## License

This project is licensed under the MIT License - see LICENSE file for details.

**You are free to:**
- Use commercially
- Modify the code
- Distribute copies
- Use privately

**Conditions:**
- Include license and copyright notice
- State changes made

---

## References

- [Deep Reinforcement Learning with Double Q-learning](https://arxiv.org/abs/1509.06461)
- [Playing Atari with Deep Reinforcement Learning](https://arxiv.org/abs/1312.5602)
- [OpenAI Gymnasium Documentation](https://gymnasium.farama.org/)
- [PyTorch Documentation](https://pytorch.org/)

---

## Contact & Support

For questions or issues:
- Check `DQN_GUIDE.md` for detailed explanations
- Review code comments for implementation details
- Test with simple environments first (CartPole-v1)

---

## Changelog

### Version 1.0 (Current)
- Initial DQN implementation
- LunarLander training support
- Training and evaluation scripts
- Visualization features
- Comprehensive documentation

---

## Acknowledgments

Built with:
- **PyTorch** - Deep learning framework
- **Gymnasium** - OpenAI environment library
- **NumPy** - Numerical computing

---

**Happy Learning! 🚀**

For more details on DQN theory and implementation, see `DQN_GUIDE.md`.
