import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import flappy_bird_gymnasium
import os
import matplotlib.pyplot as plt

# 策略网络
class PolicyNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(PolicyNetwork, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
            nn.Softmax(dim=-1)
        )

    def forward(self, x):
        return self.net(x)

# 值函数网络（基线网络）
class ValueNetwork(nn.Module):
    def __init__(self, state_dim):
        super(ValueNetwork, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)  # 输出状态价值
        )

    def forward(self, x):
        return self.net(x)

# 创建环境
env = gym.make("FlappyBird-v0")
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n

# 初始化网络
policy = PolicyNetwork(state_dim, action_dim)
value_net = ValueNetwork(state_dim)  # 基线网络

# 优化器
policy_optimizer = optim.Adam(policy.parameters(), lr=1e-4)
value_optimizer = optim.Adam(value_net.parameters(), lr=1e-3)  # 值网络通常需要更大的学习率

gamma = 0.99
num_episodes = 100000

# 保存目录
save_dir = "reinforce_baseline_flappy_bird"
os.makedirs(save_dir, exist_ok=True)
os.makedirs(f"{save_dir}/checkpoints", exist_ok=True)
os.makedirs(f"{save_dir}/plots", exist_ok=True)

def select_action(state):
    """选择动作，返回动作和对数概率"""
    state = torch.tensor(state, dtype=torch.float32)
    probs = policy(state)
    dist = torch.distributions.Categorical(probs)
    action = dist.sample()
    return action.item(), dist.log_prob(action)

def compute_returns_and_advantages(rewards, states, value_net, gamma=0.99):
    """
    计算带基线的回报和优势函数
    
    参数:
        rewards: 奖励列表
        states: 状态列表
        value_net: 值网络
        gamma: 折扣因子
    
    返回:
        returns: 折扣回报
        advantages: 优势函数 A(s,a) = G - V(s)
    """
    returns = []
    advantages = []
    G = 0
    
    # 从后向前计算回报
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)
    
    # 转换为tensor
    returns = torch.tensor(returns, dtype=torch.float32)
    
    # 计算状态值
    if len(states) > 0:
        # 将状态堆叠成batch
        states_tensor = torch.stack([torch.tensor(s, dtype=torch.float32) for s in states])
        state_values = value_net(states_tensor).squeeze()
        
        # 计算优势函数: A(s,a) = G - V(s)
        advantages = returns - state_values.detach()  # 分离梯度，不反向传播到策略网络
        
        # 可选：标准化优势函数（进一步减小方差）
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    else:
        advantages = returns
    
    return returns, advantages

# 初始化记录
episode_rewards = []
episode_losses = []
episode_value_losses = []
episode_lengths = []
all_advantages = []  # 记录优势函数，用于监控

# 训练循环
for episode in range(num_episodes):
    state, _ = env.reset()
    log_probs = []
    rewards = []
    states = []
    values = []
    
    done = False
    while not done:
        # 存储状态用于值网络
        states.append(state)
        
        # 选择动作
        action, log_prob = select_action(state)
        
        # 执行动作
        next_state, reward, terminated, truncated, _ = env.step(action)
        
        # 记录
        log_probs.append(log_prob)
        rewards.append(reward)
        
        state = next_state
        done = terminated or truncated
    
    # 计算本episode的总奖励
    total_reward = sum(rewards)
    episode_rewards.append(total_reward)
    episode_lengths.append(len(rewards))
    
    # 计算回报和优势函数
    returns, advantages = compute_returns_and_advantages(rewards, states, value_net, gamma)
    
    # 记录平均优势用于监控
    all_advantages.append(advantages.mean().item() if len(advantages) > 0 else 0)
    
    # ========== 更新策略网络 (Actor) ==========
    policy_loss_list = []
    for log_prob, advantage in zip(log_probs, advantages):
        # 带基线的策略梯度: -A(s,a) * log π(a|s)
        policy_loss_list.append(-log_prob * advantage)
    
    policy_loss = torch.stack(policy_loss_list).sum()
    episode_losses.append(policy_loss.item())
    
    # 策略网络优化
    policy_optimizer.zero_grad()
    policy_loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=0.5)  # 梯度裁剪
    policy_optimizer.step()
    
    # ========== 更新值网络 (Critic) ==========
    # 值网络的目标是预测回报G
    value_loss_list = []
    for state_tensor, G in zip(states, returns):
        state_tensor = torch.tensor(state_tensor, dtype=torch.float32)
        predicted_value = value_net(state_tensor).squeeze()
        
        # 值网络的损失：MSE between predicted V(s) and return G
        value_loss_list.append((predicted_value - G) ** 2)
    
    value_loss = torch.stack(value_loss_list).mean()
    episode_value_losses.append(value_loss.item())
    
    # 值网络优化
    value_optimizer.zero_grad()
    value_loss.backward()
    torch.nn.utils.clip_grad_norm_(value_net.parameters(), max_norm=0.5)
    value_optimizer.step()
    
    # 定期打印训练信息
    if (episode + 1) % 1000 == 0:
        avg_reward = np.mean(episode_rewards[-1000:]) if len(episode_rewards) >= 1000 else np.mean(episode_rewards)
        avg_loss = np.mean(episode_losses[-1000:]) if len(episode_losses) >= 1000 else np.mean(episode_losses)
        avg_value_loss = np.mean(episode_value_losses[-1000:]) if len(episode_value_losses) >= 1000 else np.mean(episode_value_losses)
        avg_advantage = np.mean(all_advantages[-1000:]) if len(all_advantages) >= 1000 else np.mean(all_advantages)
        
        print(f"Episode {episode + 1}:")
        print(f"  Avg Reward = {avg_reward:.2f}, Avg Length = {np.mean(episode_lengths[-100:]):.2f}")
        print(f"  Policy Loss = {avg_loss:.4f}, Value Loss = {avg_value_loss:.4f}")
        print(f"  Avg Advantage = {avg_advantage:.4f}")
    
    # 定期保存模型
    if (episode + 1) % 1000 == 0:
        checkpoint_path = f"{save_dir}/checkpoints/model_episode.pth"
        torch.save({
            'episode': episode + 1,
            'policy_state_dict': policy.state_dict(),
            'value_state_dict': value_net.state_dict(),
            'policy_optimizer': policy_optimizer.state_dict(),
            'value_optimizer': value_optimizer.state_dict(),
            'avg_reward': avg_reward,
        }, checkpoint_path)
        
        # 生成训练图表
        plt.figure(figsize=(20, 5))
        
        # 1. 奖励曲线
        plt.subplot(1, 4, 1)
        window = 100
        if len(episode_rewards) >= window:
            moving_avg = np.convolve(episode_rewards, np.ones(window)/window, mode='valid')
            plt.plot(range(window-1, len(episode_rewards)), moving_avg, label=f'MA{window}')
        plt.plot(episode_rewards, alpha=0.3)
        plt.xlabel('Episode')
        plt.ylabel('Total Reward')
        plt.title('Training Rewards')
        plt.grid(True, alpha=0.3)
        
        # 2. 策略损失
        plt.subplot(1, 4, 2)
        if len(episode_losses) >= window:
            moving_avg = np.convolve(episode_losses, np.ones(window)/window, mode='valid')
            plt.plot(range(window-1, len(episode_losses)), moving_avg, label=f'MA{window}')
        plt.plot(episode_losses, alpha=0.3)
        plt.xlabel('Episode')
        plt.ylabel('Policy Loss')
        plt.title('Policy Loss')
        plt.grid(True, alpha=0.3)
        
        # 3. 值网络损失
        plt.subplot(1, 4, 3)
        if len(episode_value_losses) >= window:
            moving_avg = np.convolve(episode_value_losses, np.ones(window)/window, mode='valid')
            plt.plot(range(window-1, len(episode_value_losses)), moving_avg, label=f'MA{window}')
        plt.plot(episode_value_losses, alpha=0.3)
        plt.xlabel('Episode')
        plt.ylabel('Value Loss')
        plt.title('Value Network Loss')
        plt.grid(True, alpha=0.3)
        
        # 4. 优势函数
        plt.subplot(1, 4, 4)
        if len(all_advantages) >= window:
            moving_avg = np.convolve(all_advantages, np.ones(window)/window, mode='valid')
            plt.plot(range(window-1, len(all_advantages)), moving_avg, label=f'MA{window}')
        plt.plot(all_advantages, alpha=0.3)
        plt.xlabel('Episode')
        plt.ylabel('Advantage')
        plt.title('Advantage Function')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = f"{save_dir}/plots/training_progress_ep.png"
        plt.savefig(plot_path, dpi=100, bbox_inches='tight')
        plt.close()

# 保存最终模型
final_path = f"{save_dir}/final_model.pth"
torch.save({
    'policy': policy.state_dict(),
    'value_net': value_net.state_dict(),
    'policy_optimizer': policy_optimizer.state_dict(),
    'value_optimizer': value_optimizer.state_dict(),
}, final_path)

env.close()