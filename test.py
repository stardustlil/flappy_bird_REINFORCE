import gymnasium as gym
import torch
import torch.nn as nn
import numpy as np
import flappy_bird_gymnasium
import time

class PolicyNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(PolicyNetwork, self).__init__()

        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
            nn.Softmax(dim=-1)
        )

    def forward(self, x):
        return self.net(x)


model_path = "reinforce_flappy_bird\checkpoints\policy_episode_11000.pth"

env = gym.make("FlappyBird-v0", render_mode="human")

state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n

policy = PolicyNetwork(state_dim, action_dim)

checkpoint = torch.load(
    model_path,
    map_location=torch.device("cpu"),
    weights_only=False
)
policy.load_state_dict(checkpoint["model_state_dict"])

policy.eval()   # 🔥 非常重要：切换到评估模式


def select_action(state):
    state = torch.tensor(state, dtype=torch.float32)

    with torch.no_grad():   # 测试时不要计算梯度
        probs = policy(state)

    action = torch.argmax(probs).item()   # 贪心选择

    return action



num_test_episodes = 10
all_rewards = []

for episode in range(num_test_episodes):

    state, _ = env.reset()
    done = False
    total_reward = 0

    while not done:

        action = select_action(state)

        next_state, reward, terminated, truncated, _ = env.step(action)

        state = next_state
        total_reward += reward
        done = terminated or truncated

        time.sleep(0.01)   # 控制速度（可删）

    all_rewards.append(total_reward)

    print(f"Test Episode {episode+1}: Reward = {total_reward}")

env.close()

print("\n==============================")
print("测试完成")
print(f"平均奖励: {np.mean(all_rewards):.2f}")
print(f"最高奖励: {np.max(all_rewards):.2f}")
print("==============================")