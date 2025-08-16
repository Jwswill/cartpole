import os  # 폴더 생성 및 파일 저장에 사용
import gym  # OpenAI Gym 환경을 불러오기 위한 모듈
import torch  # PyTorch 기본 모듈
import random  # 무작위 수 생성용
import numpy as np  # 수치 계산을 위한 라이브러리
import matplotlib.pyplot as plt  # 학습 결과 시각화용
from collections import deque  # 메모리를 위한 double-ended queue
from torch import nn  # 신경망 레이어 구성
from torch.optim import Adam  # 옵티마이저 (Adam)

# ------------------ 하이퍼파라미터 설정 ------------------
EPISODES = 300  # 최대 에피소드 수
BATCH_SIZE = 64  # 한 번에 학습할 샘플 수
LEARNING_RATE = 0.001  # 학습률
DISCOUNT_FACTOR = 0.99  # 미래 보상 감쇠 비율
EPSILON_START = 1.0  # 초기 탐험 확률
EPSILON_DECAY = 0.999  # 탐험 확률 감소율
EPSILON_MIN = 0.01  # 최소 탐험 확률
TRAIN_START = 1000  # 몇 개 이상 샘플이 쌓여야 학습 시작
MEMORY_SIZE = 2000  # 최대 메모리 크기

# ------------------ DQN 모델 정의 ------------------
class DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(state_size, 24)  # 첫 번째 은닉층
        self.fc2 = nn.Linear(24, 24)          # 두 번째 은닉층
        self.fc3 = nn.Linear(24, action_size) # 출력층 (Q-value)

    def forward(self, x):
        x = torch.relu(self.fc1(x))  # ReLU 활성화 함수 사용
        x = torch.relu(self.fc2(x))
        return self.fc3(x)  # 최종 Q-value 출력

# ------------------ DQN 에이전트 정의 ------------------
class DQNAgent:
    def __init__(self, state_size, action_size):
        self.render = False  # 시각화 여부
        self.state_size = state_size
        self.action_size = action_size
        self.epsilon = EPSILON_START  # 초기 탐험률

        self.model = DQN(state_size, action_size)  # 온라인 모델
        self.target_model = DQN(state_size, action_size)  # 타겟 모델
        self.update_target_model()  # 타겟 모델 초기화

        self.memory = deque(maxlen=MEMORY_SIZE)  # 경험 리플레이 버퍼
        self.optimizer = Adam(self.model.parameters(), lr=LEARNING_RATE)  # 옵티마이저
        self.criterion = nn.MSELoss()  # 손실 함수

    def update_target_model(self):
        # 타겟 모델의 가중치를 온라인 모델로 복사
        self.target_model.load_state_dict(self.model.state_dict())

    def get_action(self, state):
        # 탐험 vs. 활용
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)
        state = torch.FloatTensor(state)
        with torch.no_grad():
            q_values = self.model(state)
        return torch.argmax(q_values).item()

    def append_sample(self, state, action, reward, next_state, done):
        # 경험을 메모리에 저장
        self.memory.append((state, action, reward, next_state, done))

    def train_model(self):
        if len(self.memory) < TRAIN_START:
            return  # 학습 안함

        # 미니배치 생성
        mini_batch = random.sample(self.memory, BATCH_SIZE)
        states, actions, rewards, next_states, dones = zip(*mini_batch)

        # 텐서 변환
        states = torch.FloatTensor(np.vstack(states))
        next_states = torch.FloatTensor(np.vstack(next_states))
        actions = torch.LongTensor(actions).unsqueeze(1)
        rewards = torch.FloatTensor(rewards)
        dones = torch.FloatTensor(dones)

        # 현재 Q값
        q_values = self.model(states).gather(1, actions).squeeze()

        # 다음 상태에서의 최대 Q값
        next_q = self.target_model(next_states).max(1)[0]

        # 벨만 방정식으로 목표값 계산
        targets = rewards + (1 - dones) * DISCOUNT_FACTOR * next_q

        # 손실 계산 및 역전파
        loss = self.criterion(q_values, targets.detach())
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # epsilon 감소
        if self.epsilon > EPSILON_MIN:
            self.epsilon *= EPSILON_DECAY

# ------------------ 학습 루프 ------------------
if __name__ == "__main__":
    env = gym.make('CartPole-v1')
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n
    agent = DQNAgent(state_size, action_size)

    scores, episodes = [], []

    for e in range(EPISODES):
        done = False
        score = 0
        state, _ = env.reset()
        state = np.reshape(state, [1, state_size])

        while not done:
            if agent.render:
                env.render()

            action = agent.get_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            next_state = np.reshape(next_state, [1, state_size])

            # 실패하면 큰 페널티
            reward = reward if not done or score == 499 else -100

            # 메모리에 저장
            agent.append_sample(state, action, reward, next_state, done)

            # 학습 수행
            if len(agent.memory) >= TRAIN_START:
                agent.train_model()

            score += reward
            state = next_state

            if done:
                agent.update_target_model()  # 타겟 모델 업데이트
                score = score if score == 500 else score + 100  # 보상 보정
                scores.append(score)
                episodes.append(e)

                # 모델 및 그래프 저장
                if not os.path.exists("./save_model"):
                    os.makedirs("./save_model")
                if not os.path.exists("./save_graph"):
                    os.makedirs("./save_graph")

                torch.save(agent.model.state_dict(), "./save_model/cartpole_dqn.pth")
                plt.plot(episodes, scores, 'b')
                plt.xlabel('Episode')
                plt.ylabel('Score')
                plt.savefig("./save_graph/cartpole_dqn.png")

                print(f"episode: {e}, score: {score}, memory length: {len(agent.memory)}, epsilon: {agent.epsilon:.4f}")

                # 평균 점수가 490 넘으면 학습 조기 종료
                if np.mean(scores[-min(10, len(scores)):]) > 490:
                    print(" 평균 점수 490 초과! 학습 종료.")
                    os._exit(0)
