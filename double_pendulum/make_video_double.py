import imageio
from stable_baselines3 import SAC
from cartpole_double_swingup_env import DoubleCartPoleSwingUpEnv


def record_policy_episode(
    model_path="sac_cartpole_double_swingup",
    xml_path="cartpole_double.xml",
    output_path="cartpole_double_policy.mp4",  # use .gif or .mp4
    max_steps=2000,
    fps=50,
    deterministic=True,
    seed=42,
):
    # Create environment for RGB rendering
    env = DoubleCartPoleSwingUpEnv(
        xml_path=xml_path,
        render_mode="rgb_array",
        debug=False,
    )

    # Load trained SAC model
    model = SAC.load(model_path)

    frames = []

    obs, info = env.reset(seed=seed)

    # First frame
    frame = env.render()
    frames.append(frame)

    for step in range(max_steps):
        # Predict action from learned policy
        action, _ = model.predict(obs, deterministic=deterministic)

        obs, reward, terminated, truncated, info = env.step(action)

        frame = env.render()
        frames.append(frame)

        if terminated or truncated:
            break

    env.close()

    # Save depending on file extension
    if output_path.endswith(".gif"):
        duration = 1 / fps
        imageio.mimsave(output_path, frames, duration=duration)
        print(f"GIF saved to: {output_path}")

    elif output_path.endswith(".mp4"):
        writer = imageio.get_writer(output_path, fps=fps)
        for frame in frames:
            writer.append_data(frame)
        writer.close()
        print(f"MP4 video saved to: {output_path}")

    else:
        raise ValueError("Output file must end with .gif or .mp4")


if __name__ == "__main__":
    record_policy_episode(
        model_path="checkpoints_double_sac/sac_cartpole_double_1200000_steps.zip",
        output_path="cartpole_policy_test.mp4",  # or "cartpole_policy.gif"
        max_steps=2000,
        fps=50,
        deterministic=True,
    )
