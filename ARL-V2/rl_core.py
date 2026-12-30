"""
AutoRL training and evaluation method, version 2.

Replaces three parts of rl_pdm.py that let agents look good without learning:
  * training stopped on an episode count, before PPO and REINFORCE made any update
  * evaluation dropped every early replace signal
  * the score gave its best wear margin to tools that ran past the threshold

rl_pdm.py still holds the V1 method, the environment rules and the attention layers that work.
"""
import json
import os
from datetime import datetime
from typing import Callable, Dict, List, Optional

import gymnasium as gym
import numpy as np
import pandas as pd
import torch as th
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3 import A2C, DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import DummyVecEnv

import rl_pdm

METHOD = 2
SMOOTH = 25        # rolling average over this many past readings
HISTORY = 8        # readings the agent sees at once
STRIDE = 5         # steps between those readings
CONFIRM = 3        # replace signals in a row before the tool is replaced, so one noisy reading cannot trigger it
TARGET = 0.9       # the replacement window starts at this share of the threshold
REWARD_SCALE = 0.01
NOISE = 0.3        # random noise on training readings, in standard deviations
PREVENTIVE = "Preventive maintenance (fixed schedule)"
CHECKPOINTS = 40   # full test runs on the training tool during training

NOT_SENSORS = {"time", "tool_wear", "action_code"}


# --- DATA ---
def sensor_names(columns) -> List[str]:
    return [c for c in columns if str(c).lower() not in NOT_SENSORS and not str(c).startswith("Unnamed")]


class Tool:
    """One recorded tool run: smoothed sensor readings and the wear the agent never sees."""

    def __init__(self, data_file, smooth: int = SMOOTH, age: bool = False):
        data = pd.read_csv(data_file)
        self.sensors = sensor_names(data.columns)
        self.wear = data["tool_wear"].to_numpy(dtype=float)
        readings = data[self.sensors]
        # A rolling average of past readings only, so it could run live on a machine.
        self.readings = readings.rolling(smooth, min_periods=1).mean().to_numpy(dtype=np.float64)
        self.has_age = age
        if age:  # steps since the tool was fitted, as an extra input
            self.readings = np.column_stack([self.readings, np.arange(len(data), dtype=float)])

    def observations(self, mean, std, history: int = HISTORY, stride: int = STRIDE) -> np.ndarray:
        """Row t holds the readings at t, t-stride, ... Newest first, scaled with the training tool's statistics."""
        scaled = np.clip((self.readings - np.asarray(mean)) / np.asarray(std), -5, 5).astype(np.float32)
        steps = np.arange(len(scaled))[:, None] - np.arange(history)[None, :] * stride
        return scaled[np.maximum(steps, 0)].reshape(len(scaled), -1)


def scaling(tools: List[Tool]):
    """Mean and spread of each sensor over all training tools. Saved with the agent and reused in evaluation."""
    readings = np.vstack([t.readings for t in tools])
    std = readings.std(axis=0)
    return readings.mean(axis=0), np.where(std > 1e-9, std, 1.0)


# --- REWARD RULES (the same as V1) ---
def replace_reward(wear: float, threshold: float, r) -> float:
    _, r2, r3, r4 = r
    if wear > threshold:
        return r2 * 0.5
    ratio = wear / threshold
    bonus = 1.0 if ratio > 0.9 else 0.6 if ratio > 0.8 else 0.3 if ratio > 0.7 else 0.0
    return r3 + r4 * bonus


class ToolEnv(gym.Env):
    """
    Replay recorded tool runs. Actions: 0 = replace, 1 = continue.

    Each episode picks one of the training tools and starts at a random point of its life. Starting
    always from a new tool means random exploration replaces it within a few steps, so the agent
    would never see a worn tool.
    """

    def __init__(self, tools: List[Tool], threshold: float, rewards, mean, std):
        super().__init__()
        self.threshold, self.rewards = threshold, rewards
        self.runs = []
        # Sensors are noisy, the step counter is not.
        noise = np.full(tools[0].readings.shape[1], NOISE)
        if tools[0].has_age:
            noise[-1] = 0.0
        self.noise = np.tile(noise, HISTORY)
        for tool in tools:
            over = np.where(tool.wear > threshold)[0]
            last_start = int(over[0]) if len(over) else len(tool.wear) - 1
            self.runs.append((tool.observations(mean, std), tool.wear, max(SMOOTH + 1, last_start)))
        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Box(-np.inf, np.inf, (self.runs[0][0].shape[1],), np.float32)
        self.obs, self.wear, self.t = self.runs[0][0], self.runs[0][1], 0

    def _look(self):
        return self.obs[self.t] + (self.noise * self.np_random.standard_normal(len(self.noise))).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.obs, self.wear, last_start = self.runs[int(self.np_random.integers(len(self.runs)))]
        self.t = int(self.np_random.integers(SMOOTH, last_start))
        return self._look(), {}

    def step(self, action):
        wear = self.wear[self.t]
        if action == 0:
            return self._look(), REWARD_SCALE * replace_reward(wear, self.threshold, self.rewards), True, False, {}
        if wear > self.threshold:
            return self._look(), REWARD_SCALE * self.rewards[1], True, False, {}
        self.t += 1
        end_of_file = self.t >= len(self.wear) - 1
        return self._look(), REWARD_SCALE * self.rewards[0], False, end_of_file, {}


# --- WHAT A POLICY DOES WITH ONE TOOL ---
def confirmed(actions, confirm: int = CONFIRM) -> np.ndarray:
    """
    True at each step where the last `confirm` outputs were all replace. Nothing counts during the
    first SMOOTH readings of a tool, because the rolling average is not ready. The rule uses only the
    number of readings, never the wear.
    """
    replace = (np.asarray(actions) == 0).astype(int)
    run = np.convolve(replace, np.ones(confirm, dtype=int))[:len(replace)]
    ready = run >= confirm
    ready[:SMOOTH - 1] = False
    return ready


def outcome_reward(first: Optional[int], wear, threshold: float, rewards) -> float:
    """Total reward of one tool run from new, replaced at step `first` (None = never)."""
    over = np.where(np.asarray(wear) > threshold)[0]
    crossing = int(over[0]) if len(over) else None
    if crossing is not None and (first is None or first >= crossing):
        return crossing * rewards[0] + (rewards[1] * 0.5 if first == crossing else rewards[1])
    if first is None:
        return (len(wear) - 1) * rewards[0]
    return first * rewards[0] + replace_reward(wear[first], threshold, rewards)


def run_outcome(actions, wear, threshold: float, rewards, confirm: int = CONFIRM) -> Dict:
    """Follow the agent from a new tool until it replaces it, or to the end if it never does."""
    wear = np.asarray(wear, dtype=float)
    signals = np.where(confirmed(actions, confirm))[0]
    over = np.where(wear > threshold)[0]
    first = int(signals[0]) if len(signals) else None
    crossing = int(over[0]) if len(over) else None
    violated = crossing is not None and (first is None or first >= crossing)
    reward = outcome_reward(first, wear, threshold, rewards)
    usage = float(wear[first] / threshold) if first is not None else None
    return {
        "first": first, "crossing": crossing, "violated": bool(violated), "replaced": first is not None,
        "wear": float(wear[first]) if first is not None else None, "usage": usage, "reward": float(reward),
        "in_window": bool(not violated and usage is not None and usage >= TARGET),
        "score": run_score(first, crossing, violated, reward, wear, threshold, rewards),
    }


def run_score(first, crossing, violated, reward, wear, threshold, rewards) -> float:
    """
    0 to 1. Same weights as V1: 40% wear margin, 30% reward, 30% violations and replacements.
    The margin only earns points when the tool was replaced in time, so overrunning cannot win.
    """
    safe = first is not None and not violated
    margin = max(0.0, 1 - (threshold - wear[first]) / threshold) ** 3 if safe else 0.0
    end = crossing if crossing is not None else len(wear)
    best = max(t * rewards[0] + replace_reward(wear[t], threshold, rewards) for t in range(max(1, end)))
    worst = rewards[1]
    reward_part = float(np.clip((reward - worst) / (best - worst), 0, 1))
    return float(0.4 * margin + 0.3 * reward_part + 0.15 * (not violated) + 0.15 * safe)


# --- ATTENTION LAYERS THAT WERE BROKEN IN V1 ---
class SensorSelfAttention(BaseFeaturesExtractor):
    """
    Self-attention across sensors: each sensor's recent history is one token.
    V1 took the softmax across the batch, so a decision depended on unrelated time steps.
    """

    def __init__(self, observation_space, features_dim: int = 64, history: int = HISTORY):
        super().__init__(observation_space, features_dim)
        self.history, self.n = history, observation_space.shape[0] // history
        self.embed = nn.Linear(history, features_dim)
        self.sensor = nn.Parameter(th.randn(1, self.n, features_dim) * 0.02)
        self.q, self.k, self.v = (nn.Linear(features_dim, features_dim) for _ in range(3))
        self.norm1, self.norm2 = nn.LayerNorm(features_dim), nn.LayerNorm(features_dim)
        self.ffn = nn.Sequential(nn.Linear(features_dim, 2 * features_dim), nn.ReLU(),
                                 nn.Linear(2 * features_dim, features_dim))

    def forward(self, obs):
        x = self.embed(obs.view(-1, self.history, self.n).transpose(1, 2)) + self.sensor
        weights = th.softmax(self.q(x) @ self.k(x).transpose(1, 2) / x.shape[-1] ** 0.5, dim=-1)
        x = self.norm1(x + weights @ self.v(x))
        return self.norm2(x + self.ffn(x)).mean(dim=1)


class WindowTemporalAttention(BaseFeaturesExtractor):
    """
    Attention over the recent history, with sinusoidal position encoding by age of the reading.
    V1 used a counter of network calls as the time, which never reset and was the same for a whole batch.
    """

    def __init__(self, observation_space, features_dim: int = 64, history: int = HISTORY):
        super().__init__(observation_space, features_dim)
        self.history, self.n = history, observation_space.shape[0] // history
        self.embed = nn.Linear(self.n, features_dim)
        age = th.arange(history).float().unsqueeze(1)
        rate = th.exp(th.arange(0, features_dim, 2).float() * (-np.log(10000.0) / features_dim))
        encoding = th.zeros(history, features_dim)
        encoding[:, 0::2], encoding[:, 1::2] = th.sin(age * rate), th.cos(age * rate)
        self.register_buffer("encoding", encoding)
        self.score = nn.Sequential(nn.Linear(features_dim, features_dim), nn.Tanh(), nn.Linear(features_dim, 1))
        self.out = nn.Sequential(nn.Linear(features_dim, features_dim), nn.ReLU())

    def forward(self, obs):
        x = self.embed(obs.view(-1, self.history, self.n)) + self.encoding
        return self.out((th.softmax(self.score(x), dim=1) * x).sum(dim=1))


# --- TRAINING ---
# Every algorithm gets the same number of environment steps. These settings make sure each one
# learns throughout that budget; learning rate and gamma come from the grid.
ALGO_SETTINGS = {
    "PPO": dict(n_steps=1024, batch_size=64, n_epochs=10, ent_coef=0.01),
    "A2C": dict(n_steps=64, ent_coef=0.01),
    "REINFORCE": dict(n_steps=512, ent_coef=0.01),
    "DQN": dict(buffer_size=50_000, learning_starts=1000, train_freq=4, target_update_interval=1000,
                exploration_fraction=0.3, exploration_final_eps=0.02),
}


def algo_settings(algo: str, steps: int) -> Dict:
    """ALGO_SETTINGS, shortened for smoke tests so that even 100 steps run the learning code once."""
    settings = dict(ALGO_SETTINGS[algo])
    if "n_steps" in settings:
        settings["n_steps"] = min(settings["n_steps"], steps)
    if "learning_starts" in settings:
        settings["learning_starts"] = min(settings["learning_starts"], steps // 5)
    return settings


class ProgressCallback(BaseCallback):
    """At regular intervals, run the current policy on every whole training tool, and remember the best one."""

    def __init__(self, tools: List[Tool], observations, threshold, rewards, total_steps: int,
                 report: Optional[Callable]):
        super().__init__()
        self.runs = list(zip(observations, [t.wear for t in tools]))
        self.threshold, self.rewards = threshold, rewards
        self.every = max(10, total_steps // CHECKPOINTS)
        self.next = self.every
        self.report = report
        self.history = {"steps": [], "score": [], "reward": [], "wear": [], "violations": []}
        self.best_score, self.best_weights, self.best_step = -1.0, None, 0

    def check(self):
        outcomes = [run_outcome(self.model.predict(obs, deterministic=True)[0], wear, self.threshold, self.rewards)
                    for obs, wear in self.runs]
        score = float(np.mean([o["score"] for o in outcomes]))
        h = self.history
        h["steps"].append(int(self.num_timesteps))
        h["score"].append(score)
        h["reward"].append(float(np.mean([o["reward"] for o in outcomes])))
        # A tool that was never replaced counts with its wear at the end of the file.
        h["wear"].append(float(np.mean([o["wear"] if o["replaced"] else w[-1]
                                        for o, (_, w) in zip(outcomes, self.runs)])))
        h["violations"].append(float(np.mean([o["violated"] for o in outcomes])))
        if score > self.best_score and getattr(self.model, "_n_updates", 0) > 0:
            self.best_score, self.best_step = score, int(self.num_timesteps)
            self.best_weights = {k: v.detach().clone() for k, v in self.model.policy.state_dict().items()}
        if self.report:
            self.report(h)

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next:
            self.next += self.every
            self.check()
        return True


ATTENTION_LAYERS = {
    "Temporal": (WindowTemporalAttention, "TP"),
    "SelfAttn": (SensorSelfAttention, "SA"),
    "MultiHead": (rl_pdm.MultiHeadAttentionExtractor, "MH"),
    "NW": (rl_pdm.NadarayaWatsonExtractor, "NW"),
}


def reward_rules():
    return rl_pdm.R1, rl_pdm.R2, rl_pdm.R3, rl_pdm.R4


def train_agent(files: List[str], names: List[str], algo: str, lr: float, gamma: float, steps: int,
                threshold: float, attention: Optional[str] = None, seed: int = 0, use_age: bool = False,
                report: Optional[Callable] = None, models_dir: str = "models") -> Dict:
    """
    Train one agent on one or more tools, keep its best checkpoint and save it.

    report(history) is called about 40 times with the curves so far.
    Raises ValueError for settings that cannot work, so nothing is silently trained as something else.
    """
    if attention is not None and attention not in ATTENTION_LAYERS:
        raise ValueError(f"Unknown attention mechanism '{attention}'. Choose from {', '.join(ATTENTION_LAYERS)}.")
    tools = [Tool(f, age=use_age) for f in files]
    if len({tuple(t.sensors) for t in tools}) != 1:
        raise ValueError("The training files do not all have the same sensor columns.")
    rewards = reward_rules()
    mean, std = scaling(tools)
    observations = [t.observations(mean, std) for t in tools]

    policy = {}
    if attention:
        layer, _ = ATTENTION_LAYERS[attention]
        policy = dict(features_extractor_class=layer, features_extractor_kwargs=dict(features_dim=64))
    algorithms = {"PPO": PPO, "A2C": A2C, "DQN": DQN, "REINFORCE": rl_pdm.REINFORCE}
    env = DummyVecEnv([lambda: ToolEnv(tools, threshold, rewards, mean, std)])
    model = algorithms[algo]("MlpPolicy", env, learning_rate=lr, gamma=gamma, seed=seed, device="cpu",
                             policy_kwargs=policy, **algo_settings(algo, steps))
    progress = ProgressCallback(tools, observations, threshold, rewards, steps, report)
    model.learn(total_timesteps=steps, callback=progress)
    updates = int(model._n_updates)
    if progress.best_weights is not None:
        model.policy.load_state_dict(progress.best_weights)

    outcomes = [run_outcome(model.predict(obs, deterministic=True)[0], t.wear, threshold, rewards)
                for obs, t in zip(observations, tools)]
    # Everything needed to rebuild the agent's view of a new tool travels inside the saved file.
    model.autorl = {"method": METHOD, "mean": mean.tolist(), "std": std.tolist(), "sensors": tools[0].sensors,
                    "smooth": SMOOTH, "history": HISTORY, "stride": STRIDE, "confirm": CONFIRM, "age": use_age}

    schema = rl_pdm._detect_schema_from_file(files[0])
    data_name = names[0] if len(names) == 1 else f"{schema}x{len(names)}"
    suffix = (f"_{ATTENTION_LAYERS[attention][1]}" if attention else "") + ("_age" if use_age else "")
    stamp = datetime.now().strftime("%d-%m-%H-%M")
    # No dots in the name: Stable-Baselines3 would take the rest as a file extension.
    gamma_name = f"{gamma:g}".replace("0.", "").replace(".", "")
    length = f"{steps // 1000}k" if steps >= 1000 else str(steps)
    base = f"{algo}{suffix}_{data_name}_{length}_{lr:.0e}_{gamma_name}_s{seed}_{stamp}"
    os.makedirs(models_dir, exist_ok=True)
    filename, copy = base, 2
    while os.path.exists(os.path.join(models_dir, filename + ".zip")):
        filename, copy = f"{base}-{copy}", copy + 1
    path = os.path.join(models_dir, filename)
    model.save(path + ".zip")

    replaced = [o["wear"] for o in outcomes if o["replaced"]]
    summary = {
        "score": float(np.mean([o["score"] for o in outcomes])),
        "mean_wear_at_replacement": float(np.mean(replaced)) if replaced else None,
        "tools_replaced_in_time": sum(o["replaced"] and not o["violated"] for o in outcomes),
        "violations": sum(o["violated"] for o in outcomes),
        "mean_reward": float(np.mean([o["reward"] for o in outcomes])),
    }
    metadata = {
        "method": METHOD, "algorithm": algo, "attention_mechanism": attention, "training_data": "+".join(names),
        "training_tools": names, "learning_rate": float(lr), "gamma": float(gamma), "seed": int(seed),
        "steps": int(steps), "uses_tool_age": use_age, "n_updates": updates, "best_checkpoint_step": progress.best_step,
        "training_wear_threshold": float(threshold), "training_date": stamp,
        "steps_to_wear": steps_to_wear(tools), **summary,
    }
    with open(path + "_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    return {"algorithm": algo, "attention": attention, "lr": lr, "gamma": gamma, "seed": seed, "steps": steps, "use_age": use_age,
            "tools": len(tools), "updates": updates, "best_step": progress.best_step, "history": progress.history,
            "model_filename": filename, "model_path": path, "data": "+".join(names), "threshold": threshold, **summary}


# --- EVALUATION ---
def steps_to_wear(tools: List[Tool]) -> Dict[str, int]:
    """Median step at which the training tools reach each wear level. Saved so a schedule fits any threshold."""
    table = {}
    for level in range(50, 501, 5):
        reached = [int(np.argmax(t.wear >= level)) for t in tools if (t.wear >= level).any()]
        if len(reached) > len(tools) / 2:
            table[str(level)] = int(np.median(reached))
    return table


def schedule_from(metadata: Dict, threshold: float) -> Optional[int]:
    """
    Time-based preventive maintenance: replace after a fixed number of steps, set to the point where the
    training tools typically reached 95% of the threshold being tested.
    """
    levels = {int(k): v for k, v in metadata.get("steps_to_wear", {}).items()}
    if not levels or 0.95 * threshold > max(levels):
        return None
    return int(np.interp(0.95 * threshold, list(levels), list(levels.values())))


def load_agent(model_path: str):
    metadata = rl_pdm.load_model_metadata(model_path)
    algorithms = {"PPO": PPO, "A2C": A2C, "DQN": DQN, "REINFORCE": rl_pdm.REINFORCE}
    algo = metadata.get("algorithm") or os.path.basename(model_path).split("_")[0]
    return algorithms.get(algo, PPO).load(model_path, device="cpu"), metadata


def agent_output(model, data_file) -> np.ndarray:
    """What the agent says at every step of a tool run. Works for V1 and V2 agents."""
    setup = getattr(model, "autorl", None)
    if setup:
        tool = Tool(data_file, setup["smooth"], setup.get("age", False))
        if len(tool.sensors) != len(setup["sensors"]):
            raise ValueError(f"The file has {len(tool.sensors)} sensors, the agent was trained on {len(setup['sensors'])}.")
        obs = tool.observations(setup["mean"], setup["std"], setup["history"], setup["stride"])
        return np.asarray(model.predict(obs, deterministic=True)[0]).astype(int)
    env = rl_pdm.MT_Env(data_file)
    # One reading at a time, because two V1 attention layers depend on what else is in the batch.
    obs = env.data[env.features].to_numpy(dtype=np.float32)
    return np.array([int(model.predict(row, deterministic=True)[0]) for row in obs])


def judge(raw, wear, threshold: float, method: int = METHOD) -> Dict:
    """
    Turn the agent's output into a replacement and its metrics.
    Method 2 acts on the agent's first confirmed signal. Method 1 is V1: it ignores every signal below
    95% of the threshold.
    """
    raw, wear = np.asarray(raw), np.asarray(wear, dtype=float)
    if method == 1:
        counted = (raw == 0) & (wear >= threshold * (1 - rl_pdm.IAR_RANGE))
        first = int(np.argmax(counted)) if counted.any() else None
    else:
        signals = np.where(confirmed(raw))[0]
        first = int(signals[0]) if len(signals) else None
        counted = np.zeros(len(raw), dtype=bool)
        if first is not None:
            counted[first:] = True
    over = np.where(wear > threshold)[0]
    crossing = int(over[0]) if len(over) else len(wear)
    window = np.where(wear >= TARGET * threshold)[0]
    end = first if first is not None else len(wear)
    return {
        "actions": np.where(counted, 0, 1).tolist(), "t_FR": first, "T_wt": crossing,
        "tool_usage_pct": float(wear[first] / threshold) if first is not None else None,
        "wear_at_replacement": float(wear[first]) if first is not None else None,
        "lambda": int(window[0]) - first if first is not None and len(window) else None,
        "threshold_violations": max(0, end - crossing + (method == METHOD and first is not None and first >= crossing)),
    }


def baselines(wear, threshold: float, schedule_step: Optional[int], method: int = METHOD) -> Dict[str, Dict]:
    """Rules with no learning in them. An agent has to beat these to show that it learned something."""
    n = len(wear)
    coin = np.random.default_rng(0).integers(0, 2, n)
    out = {"Always says replace": judge(np.zeros(n, int), wear, threshold, method),
           "Coin flip": judge(coin, wear, threshold, method)}
    if schedule_step is not None:
        after = np.where(np.arange(n) >= schedule_step - CONFIRM + 1, 0, 1)
        out[f"{PREVENTIVE}, step {schedule_step}"] = judge(after, wear, threshold, method)
    return out


def evaluate_agent(model_path: str, data_file: str, threshold: float, method: int = METHOD) -> Dict:
    model, metadata = load_agent(model_path)
    raw = agent_output(model, data_file)
    wear = pd.read_csv(data_file)["tool_wear"].to_numpy(dtype=float)
    lower, upper = (TARGET, 1.0) if method == METHOD else (1 - 2 * rl_pdm.IAR_RANGE, 1 + rl_pdm.IAR_RANGE)
    return {
        "method": method, "timesteps": list(range(len(wear))), "tool_wear": wear.tolist(), "raw_actions": raw.tolist(),
        "wear_threshold": float(threshold), "IAR_lower": lower * threshold, "IAR_upper": upper * threshold,
        "training_metadata": metadata, **judge(raw, wear, threshold, method),
        "baselines": baselines(wear, threshold, schedule_from(metadata, threshold), method),
    }
