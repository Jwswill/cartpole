import os
import gymnasium as gym
from gymnasium.wrappers import RecordVideo
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam

# PyTorch 모델 정의
class DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(state_size, 24)
        self.fc2 = nn.Linear(24, 24)
        self.fc3 = nn.Linear(24, action_size)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

# 에이전트 클래스
class DQNAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.model = DQN(state_size, action_size)
        self.model.load_state_dict(torch.load("./save_model/cartpole_dqn.pth"))
        self.model.eval()  # 평가 모드 설정

    def get_action(self, state):
        state_tensor = torch.FloatTensor(state)
        with torch.no_grad():
            q_values = self.model(state_tensor)
        return torch.argmax(q_values).item()

# 에이전트 테스트 함수
def test_agent(agent, save_if_score_over=500):
    # 일반 환경에서 테스트 (점수 측정용)
    env = gym.make("CartPole-v1")
    state, _ = env.reset()
    state = np.reshape(state, [1, agent.state_size])
    done = False
    score = 0

    while not done:
        action = agent.get_action(state)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        score += reward
        next_state = np.reshape(next_state, [1, agent.state_size])
        state = next_state
    env.close()

    print(f"테스트 종료 — 점수: {score}")

    # 점수 기준 초과 시 녹화 환경에서 재시행
    if score >= save_if_score_over:
        print("높은 점수 달성 — 영상 저장 시작")

        if not os.path.exists("./video"):
            os.makedirs("./video")

        env = gym.make("CartPole-v1", render_mode="rgb_array")
        env = RecordVideo(env, video_folder="./video", episode_trigger=lambda e: True)

        state, _ = env.reset()
        state = np.reshape(state, [1, agent.state_size])
        done = False

        while not done:
            action = agent.get_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            next_state = np.reshape(next_state, [1, agent.state_size])
            state = next_state

        env.close()
        print("영상 저장 완료! → ./video 폴더 확인")
    else:
        print("기준 점수 미달 — 영상 저장 생략")

# 실행
if __name__ == "__main__":
    env = gym.make("CartPole-v1")
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n
    agent = DQNAgent(state_size, action_size)
    test_agent(agent, save_if_score_over=500)