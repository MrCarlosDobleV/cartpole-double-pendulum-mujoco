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

    checkpoint_dir = "./checkpoints_double_sac/"
    os.makedirs(checkpoint_dir, exist_ok=True)

    train_env = make_env()

    checkpoint_callback = CheckpointCallback(
        save_freq=50_000,
        save_path=checkpoint_dir,
        name_prefix="sac_cartpole_double",
    )

    model_path = os.path.join(checkpoint_dir, "sac_cartpole_double_500000_steps.zip")

    if os.path.exists(model_path):
        print(f"Loading model from {model_path}...")
        model = SAC.load(model_path, env=train_env, device="cpu")
    else:
        print("No pretrained model found, starting from scratch...")
        model = SAC(
            "MlpPolicy",
            train_env,
            verbose=1,
            tensorboard_log=log_dir,
            device="cpu",
        )

    model.learn(
        total_timesteps=800_000,  # additional steps
        tb_log_name="SAC_DoubleCartPoleSwingUp",
        progress_bar=True,
        callback=checkpoint_callback,
        reset_num_timesteps=False,  # 🔥 IMPORTANT
    )

    model.save("sac_cartpole_double_swingup_final")

    train_env.close()


if __name__ == "__main__":
    main()

