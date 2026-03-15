# %% [markdown]
# # REINFORCE 算法
# 
# ## 伪代码
# 
# Input : $ \pi(a | s , \theta)$
# 
# Algorithm parameter : **setp size** $ \alpha > 0$
# 
# Initialize policy : **parameter** $\theta \in R^{d^{'}}$
# 
# Loop forever ( for each episode):
# 
# ​	Generate an episode `s0 , a0 , r1 , s1 , a1 , r2 , ... , s_t-1 , a_t-1, rt`  following  $\pi$
# 
# ​	Loop for each step of the episode `t = 0 , 1 , ... , t-1`:
# 
# ​		$G \leftarrow \sum_{k = t + 1}^{T} \gamma^{k - t - 1}R_k$
# 
# ​		$\theta \leftarrow \theta\, + \alpha \gamma^t G \nabla{\ln{\pi(a_t |s_t , \theta)}} $

# %% [markdown]
# ## code

# %%
import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import flappy_bird_gymnasium

# %% [markdown]
# ### 策略网络 
# $\pi(a | s , \theta)$

# %%
class PolicyNetwork(nn.Module):
    def __init__(self , state_dim , action_dim):
        super(PolicyNetwork , self).__init__()
        
        self.net = nn.Sequential(
            nn.Linear(state_dim , 128),
            nn.ReLU(),
            nn.Linear(128 , action_dim),
            nn.Softmax(dim = -1)
        )

    def forward(self , x):
        return self.net(x)
    
    

# %% [markdown]
# ### 创建环境

# %%
env = gym.make("FlappyBird-v0")

state_dim = env.observation_space.shape[0]
action_dim    = env.action_space.n

policy = PolicyNetwork(state_dim , action_dim)
optimizer = optim.Adam(policy.parameters() , lr = 1e-4)

gamma = 0.99

num_episodes = 50000



# %% [markdown]
# ### 选择函数 
# * input : `state`
# * output: `action` , `log_prob(action)`

# %%
def select_action(state):
    state = torch.tensor(state , dtype=torch.float32)
    probs = policy(state)

    dist = torch.distributions.Categorical(probs)

    action = dist.sample()

    return action.item() , dist.log_prob(action)


# %% [markdown]
# ### discounted回报估计
# 根据一条轨迹的rewards序列来估计每一个状态的的discounted returns , 并且减小方差。
# * input: `rewards`
# * output: `returns`
# $\\G_t \leftarrow \sum_{k = t + 1}^{T} \gamma^{k - t - 1} R_k$

# %%
def compute_returns(rewards):
    returns = []
    G = 0
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0 , G)

    returns = torch.tensor(returns)
    return (returns - returns.mean()) / (returns.std() + 1e-9)
    

# %% [markdown]
# ### Loop
# for each episode in episodes:
#     generate an episode follwing $\pi$
#     $\\Loss(\theta) = -\sum_{t = 0}^{T - 1}\ln{\pi_\theta}(a_t | , s_t)  G_t$
# 

# %%
# 添加必要的导入
import os
import matplotlib.pyplot as plt
from datetime import datetime

# 创建保存目录
save_dir = "reinforce_flappy_bird"
os.makedirs(save_dir, exist_ok=True)
os.makedirs(f"{save_dir}/checkpoints", exist_ok=True)
os.makedirs(f"{save_dir}/plots", exist_ok=True)

# 初始化记录列表
episode_rewards = []
episode_losses = []
episode_lengths = []






#%%
for episode in range(num_episodes):
    state , _ = env.reset()
    log_probs = []
    rewards = []
    done = False
    while not done:
        action , log_prob = select_action(state)
        
        next_state , reward , terminated , truncated , _ = env.step(action)

        log_probs.append(log_prob)
        rewards.append(reward)

        state = next_state
        done = terminated or truncated

    # 计算本episode的总奖励
    total_reward = sum(rewards)
    episode_rewards.append(total_reward)
    episode_lengths.append(len(rewards))

    # 计算returns和loss
    returns = compute_returns(rewards)

    loss_list = [] 
    
    for log_prob , G in zip(log_probs , returns):
        loss_list.append(-log_prob * G)

    loss = torch.stack(loss_list).sum()
    episode_losses.append(loss.item())

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    #跟踪训练进程
     # 定期打印训练信息
    if (episode + 1) % 100 == 0:
        avg_reward = np.mean(episode_rewards[-100:])
        avg_loss = np.mean(episode_losses[-100:])
        avg_length = np.mean(episode_lengths[-100:])
        print(f"Episode {episode + 1}: "
              f"Avg Reward = {avg_reward:.2f}, "
              f"Avg Loss = {avg_loss:.4f}, "
              f"Avg Length = {avg_length:.2f}")
        

     # 定期保存模型
    if (episode + 1) % 1000 == 0:
        # 保存模型
        checkpoint_path = f"{save_dir}/checkpoints/policy_episode_{episode+1}.pth"
        torch.save({
            'episode': episode + 1,
            'model_state_dict': policy.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'avg_reward': np.mean(episode_rewards[-100:]),
            'loss': loss.item(),
        }, checkpoint_path)
        print(f"模型已保存到: {checkpoint_path}")


     # 生成可视化图表
        plt.figure(figsize=(15, 5))
        
        # 1. 奖励曲线
        plt.subplot(1, 3, 1)
        window_size = 100
        if len(episode_rewards) >= window_size:
            moving_avg = np.convolve(episode_rewards, np.ones(window_size)/window_size, mode='valid')
            plt.plot(range(window_size-1, len(episode_rewards)), moving_avg, label='Moving Avg (100)')
        plt.plot(episode_rewards, alpha=0.3, label='Raw')
        plt.xlabel('Episode')
        plt.ylabel('Total Reward')
        plt.title('Training Rewards')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 2. Loss曲线
        plt.subplot(1, 3, 2)
        if len(episode_losses) >= window_size:
            moving_avg_loss = np.convolve(episode_losses, np.ones(window_size)/window_size, mode='valid')
            plt.plot(range(window_size-1, len(episode_losses)), moving_avg_loss, label='Moving Avg (100)')
        plt.plot(episode_losses, alpha=0.3, label='Raw')
        plt.xlabel('Episode')
        plt.ylabel('Loss')
        plt.title('Training Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 3. 轨迹长度曲线
        plt.subplot(1, 3, 3)
        if len(episode_lengths) >= window_size:
            moving_avg_length = np.convolve(episode_lengths, np.ones(window_size)/window_size, mode='valid')
            plt.plot(range(window_size-1, len(episode_lengths)), moving_avg_length, label='Moving Avg (100)')
        plt.plot(episode_lengths, alpha=0.3, label='Raw')
        plt.xlabel('Episode')
        plt.ylabel('Episode Length')
        plt.title('Episode Lengths')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = f"{save_dir}/plots/training_progress_ep{episode+1}.png"
        plt.savefig(plot_path, dpi=100, bbox_inches='tight')
        plt.close()
        print(f"训练进度图已保存到: {plot_path}")


# 最终保存
final_model_path = f"{save_dir}/final_model.pth"
torch.save({
    'final_episode': num_episodes,
    'model_state_dict': policy.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'final_avg_reward': np.mean(episode_rewards[-100:]),
}, final_model_path)
print(f"最终模型已保存到: {final_model_path}")

# 生成最终训练报告
print("\n" + "="*50)
print("训练完成!")
print(f"总训练回合数: {num_episodes}")
print(f"最后100回合平均奖励: {np.mean(episode_rewards[-100:]):.2f}")
print(f"最高单回合奖励: {max(episode_rewards):.2f}")
print(f"模型和训练记录保存在: {save_dir}/")
print("="*50)

env.close()




