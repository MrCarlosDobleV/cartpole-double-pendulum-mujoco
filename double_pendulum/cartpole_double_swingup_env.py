import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco
import mujoco.viewer


class DoubleCartPoleSwingUpEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(self, xml_path="cartpole_double.xml", render_mode=None, debug=True):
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

        # Observation:
        # cart_pos, cart_vel,
        # cos(theta1), sin(theta1), theta1_dot,
        # cos(theta2_abs), sin(theta2_abs), theta2_dot_abs
        self.observation_space = spaces.Box(
            low=np.array(
                [-np.inf, -np.inf, -1.0, -1.0, -np.inf, -1.0, -1.0, -np.inf],
                dtype=np.float32,
            ),
            high=np.array(
                [np.inf, np.inf, 1.0, 1.0, np.inf, 1.0, 1.0, np.inf],
                dtype=np.float32,
            ),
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

    def _get_thetas(self):
        theta1 = float(self.data.qpos[1])
        theta2_rel = float(self.data.qpos[2])
        theta2_abs = theta1 + theta2_rel
        return theta1, theta2_rel, theta2_abs

    def _get_obs(self):
        cart_pos = float(self.data.qpos[0])
        cart_vel = float(self.data.qvel[0])

        theta1, _, theta2_abs = self._get_thetas()

        theta1_dot = float(self.data.qvel[1])
        theta2_dot_rel = float(self.data.qvel[2])
        theta2_dot_abs = theta1_dot + theta2_dot_rel

        obs = np.array(
            [
                cart_pos,
                cart_vel,
                np.cos(theta1),
                np.sin(theta1),
                theta1_dot,
                np.cos(theta2_abs),
                np.sin(theta2_abs),
                theta2_dot_abs,
            ],
            dtype=np.float32,
        )
        return obs

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        mujoco.mj_resetData(self.model, self.data)  # type: ignore

        # Start near hanging-down configuration
        self.data.qpos[0] = self.np_random.uniform(-0.05, 0.05)
        self.data.qpos[1] = self.np_random.uniform(-0.05, 0.05)
        self.data.qpos[2] = self.np_random.uniform(-0.05, 0.05)

        self.data.qvel[0] = self.np_random.uniform(-0.01, 0.01)
        self.data.qvel[1] = self.np_random.uniform(-0.01, 0.01)
        self.data.qvel[2] = self.np_random.uniform(-0.01, 0.01)

        mujoco.mj_forward(self.model, self.data)  # type: ignore

        self.steps = 0
        self.episode_return = 0.0
        self.episode_count += 1

        obs = self._get_obs()
        info = {}

        if self.debug:
            theta1, theta2_rel, theta2_abs = self._get_thetas()
            theta1_dot = float(self.data.qvel[1])
            theta2_dot_rel = float(self.data.qvel[2])
            theta2_dot_abs = theta1_dot + theta2_dot_rel

            print(
                f"[RESET] Episode {self.episode_count} | "
                f"cart_pos={self.data.qpos[0]:.4f}, "
                f"theta1={theta1:.4f}, theta2_rel={theta2_rel:.4f}, theta2_abs={theta2_abs:.4f}, "
                f"cart_vel={self.data.qvel[0]:.4f}, "
                f"theta1_dot={theta1_dot:.4f}, theta2_dot_abs={theta2_dot_abs:.4f}"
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
        cart_vel = float(self.data.qvel[0])

        theta1, theta2_rel, theta2_abs = self._get_thetas()

        theta1_dot = float(self.data.qvel[1])
        theta2_dot_rel = float(self.data.qvel[2])
        theta2_dot_abs = theta1_dot + theta2_dot_rel

        u = float(action[0])

        # Swing-up reward:
        # 0 when poles hang down, larger when both become upright
        upright1 = (1.0 - np.cos(theta1)) / 2.0
        upright2 = (1.0 - np.cos(theta2_abs)) / 2.0

        reward = (
            0.4 * upright1
            + 0.6 * upright2
            + 0.2 * upright1 * upright2
            - 0.01 * cart_pos**2
            - 0.001 * cart_vel**2
            - 0.0005 * theta1_dot**2
            - 0.0005 * theta2_dot_abs**2
            - 0.00001 * u**2
        )

        self.episode_return += float(reward)

        terminated = bool(abs(cart_pos) > 2.0)
        truncated = bool(self.steps >= self.max_episode_steps)

        info = {
            "theta1": theta1,
            "theta2_rel": theta2_rel,
            "theta2_abs": theta2_abs,
            "theta1_dot": theta1_dot,
            "theta2_dot_abs": theta2_dot_abs,
            "cart_pos": cart_pos,
            "episode_step": self.steps,
            "episode_return": self.episode_return,
        }

        if terminated and self.debug:
            print(
                f"[TERMINATED] Episode {self.episode_count} | "
                f"reason=cart_out_of_bounds | step={self.steps} | "
                f"return={self.episode_return:.3f} | cart_pos={cart_pos:.4f} | "
                f"theta1={theta1:.4f} | theta2_rel={theta2_rel:.4f} | theta2_abs={theta2_abs:.4f} | "
                f"cart_vel={cart_vel:.4f} | theta1_dot={theta1_dot:.4f} | theta2_dot_abs={theta2_dot_abs:.4f} | "
                f"sim_time={self.data.time:.3f}s"
            )

        if truncated and self.debug:
            print(
                f"[TRUNCATED] Episode {self.episode_count} | "
                f"reason=max_episode_steps | step={self.steps} | "
                f"return={self.episode_return:.3f} | cart_pos={cart_pos:.4f} | "
                f"theta1={theta1:.4f} | theta2_rel={theta2_rel:.4f} | theta2_abs={theta2_abs:.4f} | "
                f"cart_vel={cart_vel:.4f} | theta1_dot={theta1_dot:.4f} | theta2_dot_abs={theta2_dot_abs:.4f} | "
                f"sim_time={self.data.time:.3f}s"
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
            self.renderer.update_scene(self.data)  # type: ignore
            return self.renderer.render()  # type: ignore

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
