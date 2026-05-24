import gymnasium as gym
from DQN_funcions import DQNAgent
import numpy as np
import torch

def render_episode(agent, render_env):
    """Helper: Run one episode and render it"""
    state, info = render_env.reset()
    done = False
    episode_reward = 0
    
    while not done:
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            q_values = agent.q_network(state_tensor)
            action = q_values.argmax(1).item()
        
        state, reward, done, truncated, info = render_env.step(action)
        render_env.render()  # Render each step
        episode_reward += reward
        
        if done or truncated:
            break
    
    return episode_reward


def train_agent():
    """Train DQN agent on LunarLander environment"""
    
    ENV_NAME = 'LunarLander'
    EPISODES = 500
    MAX_STEPS = 1000
    
    print("Starting DQN Training on", ENV_NAME)
    print("=" * 50)
    
    # Training environment (no render for speed)
    env = gym.make(ENV_NAME, render_mode=None)
    
    state, info = env.reset()
    state_size = state.shape[0]
    action_size = env.action_space.n
    
    print("State size:", state_size)
    print("Action size:", action_size)
    
    agent = DQNAgent(state_size=state_size, action_size=action_size)
    
    # Separate render environment for visualization
    render_env = gym.make(ENV_NAME, render_mode='human')
    
    episode_rewards = []
    best_reward = float('-inf')
    
    for episode in range(EPISODES):
        state, info = env.reset()
        episode_reward = 0
        
        for step in range(MAX_STEPS):
            action = agent.act(state)
            next_state, reward, done, truncated, info = env.step(action)
            agent.remember(state, action, reward, next_state, done or truncated)
            agent.train_model()
            episode_reward += reward
            state = next_state
            
            if done or truncated:
                break
        
        agent.decay_epsilon()
        episode_rewards.append(episode_reward)
        
        if episode_reward > best_reward:
            best_reward = episode_reward
            print("New best reward:", best_reward)
            torch.save(agent.q_network.state_dict(), 'dqn_lunarlander.pth')
        
        # Render every 50 episodes to show improvement
        if (episode + 1) % 50 == 0:
            avg_reward = np.mean(episode_rewards[-50:])
            print(f"Episode {episode + 1}/{EPISODES} | Avg Reward (50 ep): {avg_reward:7.2f} | Last Reward: {episode_reward:7.2f} | Epsilon: {agent.epsilon:.4f}")
            print("Rendering improvement...")
            render_episode(agent, render_env)
            print("Rendering done.\n")
    
    env.close()
    render_env.close()
    
    print("\n" + "=" * 50)
    print("Training Complete!")
    print("Best reward achieved:", best_reward)
    print("Average reward (last 50 ep):", np.mean(episode_rewards[-50:]))
    
    return agent


def evaluate_agent(agent=None):
    """Evaluate trained DQN agent on LunarLander environment"""
    
    ENV_NAME = 'LunarLander'
    NUM_EPISODES = 5
    
    print("\n" + "=" * 50)
    print("Testing DQN Agent on", ENV_NAME)
    print("=" * 50)
    
    env = gym.make(ENV_NAME, render_mode='human')
    
    state, info = env.reset()
    state_size = state.shape[0]
    action_size = env.action_space.n
    
    if agent is None:
        agent = DQNAgent(state_size=state_size, action_size=action_size)
        try:
            agent.q_network.load_state_dict(torch.load('dqn_lunarlander.pth'))
            print("Loaded trained model from dqn_lunarlander.pth")
        except:
            print("Could not load trained model, using untrained agent")
    
    episode_rewards = []
    
    for episode in range(NUM_EPISODES):
        state, info = env.reset()
        episode_reward = 0
        done = False
        
        print("\nEpisode", episode + 1, "/", NUM_EPISODES)
        
        while not done:
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            with torch.no_grad():
                q_values = agent.q_network(state_tensor)
                action = q_values.argmax(1).item()
            
            state, reward, done, truncated, info = env.step(action)
            env.render()  # Shows every state visually
            episode_reward += reward
            
            if done or truncated:
                break
        
        episode_rewards.append(episode_reward)
        print("  Reward:", f"{episode_reward:.2f}")
    
    env.close()
    
    print("\n" + "=" * 50)
    print("Evaluation Complete!")
    print("Average Reward:", f"{sum(episode_rewards) / len(episode_rewards):.2f}")
    print("Max Reward:", f"{max(episode_rewards):.2f}")
    print("Min Reward:", f"{min(episode_rewards):.2f}")


if __name__ == "__main__":
    choice = input("\nWhat would you like to do?\n1. Train agent\n2. Evaluate agent\n3. Train and Evaluate\n\nEnter choice (1/2/3): ")
    
    if choice == "1":
        agent = train_agent()
        torch.save(agent.q_network.state_dict(), 'dqn_lunarlander.pth')
    elif choice == "2":
        evaluate_agent()
    elif choice == "3":
        trained_agent = train_agent()
        torch.save(trained_agent.q_network.state_dict(), 'dqn_lunarlander.pth')
        evaluate_agent(trained_agent)
    else:
        print("Invalid choice. Please enter 1, 2, or 3.")