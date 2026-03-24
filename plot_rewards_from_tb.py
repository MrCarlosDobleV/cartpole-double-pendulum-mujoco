from pathlib import Path
from tensorboard.backend.event_processing import event_accumulator
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update(
    {
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
    }
)

log_dir = Path("double_pendulum/sac_double_logs/SAC_DoubleCartPoleSwingUp_1")
tag = "rollout/ep_rew_mean"

event_files = sorted(log_dir.glob("events.out.tfevents.*"))

all_steps = []
all_values = []
last_global_step = -1

for event_file in event_files:
    ea = event_accumulator.EventAccumulator(
        str(event_file),
        size_guidance={event_accumulator.SCALARS: 0},
    )
    ea.Reload()

    if tag not in ea.Tags()["scalars"]:
        continue

    scalar_events = ea.Scalars(tag)
    if not scalar_events:
        continue

    local_steps = np.array([x.step for x in scalar_events], dtype=np.int64)
    values = np.array([x.value for x in scalar_events], dtype=np.float64)

    # If steps restart, shift them
    if len(all_steps) > 0 and local_steps[0] <= last_global_step:
        offset = last_global_step + 1
        global_steps = local_steps + offset
    else:
        global_steps = local_steps

    all_steps.extend(global_steps)
    all_values.extend(values)
    last_global_step = max(all_steps)

all_steps = np.array(all_steps)
all_values = np.array(all_values)

with plt.xkcd():
    plt.figure(figsize=(10, 5))
    plt.plot(all_steps, all_values, linewidth=2)
    plt.xlabel("Steps")
    plt.ylabel("Mean Episode Reward")
    plt.title("SAC Agent Swing-up Inverted Double Pendulum")
    plt.grid(True)
    plt.tight_layout()
    plt.show()
