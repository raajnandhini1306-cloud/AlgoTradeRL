import os
import sys
import time
import argparse
import warnings
import numpy as np
import pandas as pd
import torch
from env.continuous_trading_env import ContinuousTradingEnv
warnings.filterwarnings("ignore")

sys.path.append(os.path.abspath("."))

from env.trading_env import TradingEnv
from agent.dqn_agent import DQNAgent
from agent.rl_models import make_model, train_model, evaluate_model, save_model, load_model


# --------------------------------------------------
# Defaults (UPDATED)
# --------------------------------------------------
DEFAULTS = {
    "models":          ["DQN", "A2C", "PPO", "SAC"],
    "dqn_episodes":    150,        # 🔥 increased
    "timesteps":       700_000,    # 🔥 increased
    "initial_cash":    100_000,
    "checkpoint_dir":  "results/checkpoints",
    "log_dir":         "results/logs",
    "results_dir":     "results",
    "seed":            42,
}


# --------------------------------------------------
# Logging
# --------------------------------------------------
def log(msg, level="INFO"):
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] [{level}] {msg}", flush=True)


def separator(title=""):
    line = "=" * 60
    if title:
        print(f"\n{line}\n  {title}\n{line}", flush=True)
    else:
        print(line, flush=True)


# --------------------------------------------------
# DQN TRAINING (FIXED)
# --------------------------------------------------
def train_dqn(df_train, df_val, episodes, initial_cash, checkpoint_dir, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)

    env = TradingEnv(df_train, initial_cash=initial_cash)

    # 🔥 FIXED AGENT CONFIG
    agent = DQNAgent(
        state_dim=env.observation_space.shape[0],
        action_dim=env.action_space.n,
        lr=5e-5,
        batch_size=64,
        epsilon_start=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.997,
        buffer_capacity=100_000,
    )

    best_val_return = -np.inf

    log(f"DQN — starting {episodes} episodes")

    for ep in range(1, episodes + 1):
        state, _ = env.reset()
        total_reward = 0
        done = False

        while not done:
            # 🔥 FIX: no forced random actions
            action = agent.select_action(state)

            next_state, reward, done, _, _ = env.step(action)

            agent.replay_buffer.push(state, action, reward, next_state, done)

            # 🔥 FIX: single training step
            agent.train_step()

            state = next_state
            total_reward += reward

        agent.decay_epsilon()
        agent.update_target()

        # Validation
        if ep % 5 == 0 or ep == episodes:
            val_metrics = _eval_dqn(agent, df_val, initial_cash)
            val_return  = val_metrics["total_return"]

            log(
                f"DQN ep {ep:>3}/{episodes} | "
                f"epsilon={agent.epsilon:.3f} | "
                f"val_return={val_return:+.2f}%"
            )

            if val_return > best_val_return:
                best_val_return = val_return
                best_path = os.path.join(checkpoint_dir, "dqn_best.pt")
                agent.save(best_path)

    final_path = os.path.join(checkpoint_dir, "dqn_final.pt")
    agent.save(final_path)

    log(f"DQN — training complete")

    return agent


def _eval_dqn(agent, data, initial_cash):
    env = TradingEnv(data, initial_cash=initial_cash)
    obs, _ = env.reset()
    done = False

    saved = agent.epsilon
    agent.epsilon = 0.0

    while not done:
        action = agent.select_action(obs)
        obs, _, done, _, _ = env.step(action)

    agent.epsilon = saved
    return env.get_metrics()


# --------------------------------------------------
# SB3 TRAINING
# --------------------------------------------------
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

def evaluate_sb3(model, model_name, df_test, initial_cash=100000):

    if model_name == "SAC":
        env = DummyVecEnv([lambda: ContinuousTradingEnv(df_test, initial_cash=initial_cash)])
    else:
        env = DummyVecEnv([lambda: TradingEnv(df_test, initial_cash=initial_cash)])

    # load normalization
    if model_name == "SAC":
        norm_path = "results/checkpoints/SAC/vec_normalize.pkl"
        if os.path.exists(norm_path):
            env = VecNormalize.load(norm_path, env)
            env.training = False
            env.norm_reward = False

    # 🔥 CRITICAL
    model.set_env(env)

    obs = env.reset()
    done = [False]

    while not done[0]:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, _ = env.step(action)

    # unwrap
    if isinstance(env, VecNormalize):
        base_env = env.venv.envs[0]
    else:
        base_env = env.envs[0]

    return base_env.get_metrics()




# --------------------------------------------------
# MAIN
# --------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=DEFAULTS["models"])
    parser.add_argument("--dqn_episodes", type=int, default=DEFAULTS["dqn_episodes"])
    parser.add_argument("--timesteps", type=int, default=DEFAULTS["timesteps"])
    parser.add_argument("--initial_cash", type=float, default=DEFAULTS["initial_cash"])
    parser.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    args = parser.parse_args()

    for d in [DEFAULTS["checkpoint_dir"], DEFAULTS["log_dir"], DEFAULTS["results_dir"]]:
        os.makedirs(d, exist_ok=True)

    separator("AlgoTradeRL Training")

    # --------------------------------------------------
    # Load data
    # --------------------------------------------------
    df_train = pd.read_csv("data/AAPL_train.csv", index_col="Date", parse_dates=True)
    df_val   = pd.read_csv("data/AAPL_val.csv",   index_col="Date", parse_dates=True)
    df_test  = pd.read_csv("data/AAPL_test.csv",  index_col="Date", parse_dates=True)

    # 🔥 seed consistency
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    trained = {}

    # --------------------------------------------------
    # Train models
    # --------------------------------------------------
    for model_name in args.models:
        separator(f"Training {model_name}")

        if model_name == "DQN":
            trained["DQN"] = train_dqn(
                df_train, df_val,
                args.dqn_episodes,
                args.initial_cash,
                DEFAULTS["checkpoint_dir"],
                args.seed,
            )
        else:
            model = make_model( model_name, df_train, device="cuda" if torch.cuda.is_available() else "cpu", initial_cash=args.initial_cash, ) 
            model = train_model( model, total_timesteps=args.timesteps, val_data=df_val, checkpoint_dir=DEFAULTS["checkpoint_dir"], log_dir=DEFAULTS["log_dir"], initial_cash=args.initial_cash, ) 
            trained[model_name] = model

    # --------------------------------------------------
    # Evaluation
    # --------------------------------------------------
    separator("Final Evaluation")

    results = []

    for name, model in trained.items():
        if name == "DQN":
            metrics = _eval_dqn(model, df_test, args.initial_cash)
        else:
            metrics = evaluate_sb3(model, name, df_test, args.initial_cash)
        metrics["model"] = name
        results.append(metrics)

        log(
            f"{name} → return={metrics['total_return']:+.2f}% | "
            f"sharpe={metrics['sharpe_ratio']:.2f}"
        )

    df_results = pd.DataFrame(results).set_index("model")
    df_results = df_results.sort_values("sharpe_ratio", ascending=False)

    print("\nFinal Comparison:\n")
    print(df_results.to_string())


if __name__ == "__main__":
    main()
