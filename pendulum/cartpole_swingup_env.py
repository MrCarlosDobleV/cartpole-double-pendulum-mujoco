import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco
import mujoco.viewer


class CartPoleSwingUpEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(self, xml_path="cartpole.xml", render_mode=None, debug=True):
        super().__init__()

        self.xml_path = xml_path
        self.render_mode = render_mode
        self.debug = debug

        self.model = mujoco.MjModel.from_xml_path(self.xml_path)  # type: ignore
        self.data = mujoco.MjData(self.model)  # type: ignore

        # One continuous action for the cart motor
        self.action_space = spaces.Box(
            low=np.array([-150.0], dtype=np.float32),
            high=np.array([150.0], dtype=np.float32),
            dtype=np.float32,
        )

        # Observation: cart_pos, cart_vel, cos(theta), sin(theta), theta_dot
        self.observation_space = spaces.Box(
            low=np.array([-np.inf, -np.inf, -1.0, -1.0, -np.inf], dtype=np.float32),
            high=np.array([np.inf, np.inf, 1.0, 1.0, np.inf], dtype=np.float32),
            dtype=np.float32,
        )

        self.frame_skip = 10
        self.max_episode_steps = 2000
        self.steps = 0

        self.episode_count = 0
        self.episode_return = 0.0

        self.viewer = None
        self.renderer = None

        if self.render_mode == "rgb_array":
            self.renderer = mujoco.Renderer(self.model, height=480, width=640)

    def _get_theta(self):
        return float(self.data.qpos[1])

    def _get_obs(self):
        cart_pos = float(self.data.qpos[0])
        theta = self._get_theta()
        cart_vel = float(self.data.qvel[0])
        theta_dot = float(self.data.qvel[1])

        obs = np.array(
            [
                cart_pos,
                cart_vel,
                np.cos(theta),
                np.sin(theta),
                theta_dot,
            ],
            dtype=np.float32,
        )
        return obs

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        mujoco.mj_resetData(self.model, self.data)  # type: ignore

        # Start near hanging-down position
        self.data.qpos[0] = self.np_random.uniform(-0.05, 0.05)
        self.data.qpos[1] = self.np_random.uniform(-0.05, 0.05)
        self.data.qvel[0] = self.np_random.uniform(-0.01, 0.01)
        self.data.qvel[1] = self.np_random.uniform(-0.01, 0.01)

        mujoco.mj_forward(self.model, self.data)  # type: ignore

        self.steps = 0
        self.episode_return = 0.0
        self.episode_count += 1

        obs = self._get_obs()
        info = {}

        if self.debug:
            print(
                f"[RESET] Episode {self.episode_count} | "
                f"cart_pos={self.data.qpos[0]:.4f}, theta={self.data.qpos[1]:.4f}, "
                f"cart_vel={self.data.qvel[0]:.4f}, theta_dot={self.data.qvel[1]:.4f}"
            )

        if self.render_mode == "human":
            self.render()

        return obs, info

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, self.action_space.low, self.action_space.high)

        self.data.ctrl[0] = float(action[0])

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)  # type: ignore

        self.steps += 1

        obs = self._get_obs()

        cart_pos = float(self.data.qpos[0])
        theta = self._get_theta()
        cart_vel = float(self.data.qvel[0])
        theta_dot = float(self.data.qvel[1])
        u = float(action[0])

        # Simple swing-up reward
        reward = (
            (1 - np.cos(theta)) / 2
            - 0.01 * cart_pos**2
            - 0.001 * cart_vel**2
            - 0.0001 * theta_dot**2
            - 0.00001 * u**2
        )

        self.episode_return += float(reward)

        # Only terminate if cart leaves the rail region
        terminated = bool(abs(cart_pos) > 2.0)
        truncated = bool(self.steps >= self.max_episode_steps)

        info = {
            "theta": theta,
            "cart_pos": cart_pos,
            "episode_step": self.steps,
            "episode_return": self.episode_return,
        }

        if terminated and self.debug:
            print(
                f"[TERMINATED] Episode {self.episode_count} | "
                f"reason=cart_out_of_bounds | step={self.steps} | "
                f"return={self.episode_return:.3f} | cart_pos={cart_pos:.4f} | "
                f"theta={theta:.4f} | cart_vel={cart_vel:.4f} | theta_dot={theta_dot:.4f} | "
                f"sim_time = {self.data.time:.3f}s"
            )

        if truncated and self.debug:
            print(
                f"[TRUNCATED] Episode {self.episode_count} | "
                f"reason=max_episode_steps | step={self.steps} | "
                f"return={self.episode_return:.3f} | cart_pos={cart_pos:.4f} | "
                f"theta={theta:.4f} | cart_vel={cart_vel:.4f} | theta_dot={theta_dot:.4f} | "
                f"sim_time = {self.data.time:.3f}s"
            )

        if self.render_mode == "human":
            self.render()

        return obs, float(reward), terminated, truncated, info

    def render(self):
        if self.render_mode == "human":
            if self.viewer is None:
                self.viewer = mujoco.viewer.launch_passive(self.model, self.data)

            self.viewer.sync()

        elif self.render_mode == "rgb_array":
            # self.renderer.update_scene(self.data, camera="track_cam")
            self.renderer.update_scene(self.data)  # type: ignore
            return self.renderer.render()  # type: ignore

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None

