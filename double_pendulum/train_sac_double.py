import os
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback
from cartpole_double_swingup_env import DoubleCartPoleSwingUpEnv


def make_env():
    env = DoubleCartPoleSwingUpEnv("cartpole_double.xml", render_mode=None, debug=False)
    env = Monitor(env)
    return env


def main():
    log_dir = "./sac_double_logs"
    os.makedirs(log_dir, exist_ok=True)

    train_env = make_env()

    # Save model every 1M steps
    checkpoint_callback = CheckpointCallback(
        save_freq=50_000,
        save_path="./checkpoints_double_sac/",
        name_prefix="sac_cartpole_double",
    )

    model = SAC(
        "MlpPolicy", train_env, verbose=1, tensorboard_log=log_dir, device="cpu"
    )

    model.learn(
        total_timesteps=500_000,
        tb_log_name="SAC_DoubleCartPoleSwingUp",
        progress_bar=True,
        callback=checkpoint_callback,
    )

    model.save("sac_cartpole_double_swingup")

    train_env.close()


if __name__ == "__main__":
    main()
