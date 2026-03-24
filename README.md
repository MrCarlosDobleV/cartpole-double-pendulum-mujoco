# CartPole Swing-Up with MuJoCo and SAC

This project implements two custom reinforcement learning environments using MuJoCo:

- A **single pendulum CartPole swing-up**
- A **double pendulum CartPole swing-up**

Both environments follow the **Gymnasium (OpenAI Gym-style) API**, making them compatible with standard RL libraries.

---

## Environments

### Single Pendulum

Custom swing-up task where the agent must balance a single pole starting from the downward position.

### Double Pendulum

More challenging version with two linked poles requiring coordinated control.

---

## Method

We train agents using **Soft Actor-Critic (SAC)** from `stable-baselines3`.

---

## Results

### Training Performance

Below is the training reward over time for both environments:

<img width="1000" height="500" alt="Inverted Pendulum" src="https://github.com/user-attachments/assets/e1a1553e-6bf9-4d2f-a69d-f6b4d1790d4b" />

<img width="1000" height="500" alt="Inverted Double Pendulum" src="https://github.com/user-attachments/assets/33fce5b1-ed92-46b8-9ce4-b7681d2bd5d1" />

---

### Learned Policy

#### Single Pendulum



https://github.com/user-attachments/assets/79b8d6a9-01fe-4105-a53a-521447d7c843



#### Double Pendulum



https://github.com/user-attachments/assets/2313e7eb-aac1-4fa2-9b92-99e2acfa601d



---

## Pretrained Models

The repository includes pretrained agents:

- `pendulum/sac_cartpole_swingup_1st_training.zip`
- `double_pendulum/sac_cartpole_double_swingup_final.zip`

You can load them with:

```python
from stable_baselines3 import SAC
model = SAC.load("double_pendulum/sac_cartpole_double_swingup_final.zip")
```

## Setup

```bash
pip install -r requirements.txt
```

---

## Training

Single pendulum:

```bash
python pendulum/train_sac.py
```

Double pendulum:

```bash
python double_pendulum/train_sac_double.py
```

-----

## Notes

- Environments are implemented using MuJoCo
- Training artifacts (logs, checkpoints) are excluded for simplicity
