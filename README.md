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

---

### Learned Policy

#### Single Pendulum

#### Double Pendulum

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

pip install -r requirements.txt

---

## Training

Single pendulum:

python pendulum/train_sac.py

Double pendulum:

python double_pendulum/train_sac_double.py

-----

## Notes

- Environments are implemented using MuJoCo
- Training artifacts (logs, checkpoints) are excluded for simplicity
