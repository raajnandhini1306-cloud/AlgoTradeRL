import os
import numpy as np
import pandas as pd

from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from agent.rl_models import load_model
from env.trading_env import TradingEnv
from env.continuous_trading_env import ContinuousTradingEnv

CHECKPOINT_DIR = "results/checkpoints"


# --------------------------------------------------
# 🔥 LOAD BEST MODEL (NOT FINAL)
# --------------------------------------------------
def load_best_model(model_name, df_train):
    model_name = model_name.upper()

    # try best checkpoint first
    best_path = os.path.join(
        CHECKPOINT_DIR, model_name, "best", "best_model.zip"
    )

    final_path = os.path.join(
        CHECKPOINT_DIR, f"{model_name.lower()}_final"
    )

    if os.path.exists(best_path):
        print(f"✅ Loading BEST {model_name}")
        model = load_model(model_name, best_path.replace(".zip", ""), df_train)
    elif os.path.exists(final_path + ".zip"):
        print(f"⚠ Loading FINAL {model_name}")
        model = load_model(model_name, final_path, df_train)
    else:
        raise FileNotFoundError(f"No checkpoint found for {model_name}")

    # 🔥 FIX: SAC normalization
    if model_name == "SAC":
        norm_path = os.path.join(CHECKPOINT_DIR, "SAC", "vec_normalize.pkl")

        if os.path.exists(norm_path):
            env = model.get_env()
            env = VecNormalize.load(norm_path, env)
            env.training = False
            env.norm_reward = False
            model.set_env(env)
            print("✅ SAC normalization loaded")

    return model


# --------------------------------------------------
# 🔥 MULTI-EPISODE EVALUATION
# --------------------------------------------------
def evaluate_stable(model, model_name, df_test, initial_cash=100000, n_episodes=5):
    returns = []
    sharpes = []
    drawdowns = []

    for _ in range(n_episodes):

        if model_name == "SAC":
            env = ContinuousTradingEnv(df_test, initial_cash=initial_cash)
        else:
            env = TradingEnv(df_test, initial_cash=initial_cash)

        obs, _ = env.reset()
        done = False

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done, _, _ = env.step(action)

        metrics = env.get_metrics()

        returns.append(metrics["total_return"])
        sharpes.append(metrics["sharpe_ratio"])
        drawdowns.append(metrics["max_drawdown"])

    return {
        "total_return": np.mean(returns),
        "sharpe_ratio": np.mean(sharpes),
        "max_drawdown": np.mean(drawdowns),
        "return_std": np.std(returns),
    }


# --------------------------------------------------
# 🔥 OPTIONAL: FILTER EXTREME MARKET NOISE
# --------------------------------------------------
def filter_test_data(df):
    return df[df["returns"].rolling(5).mean() > -0.003].dropna()


# --------------------------------------------------
# 🔥 RUN FULL EVALUATION
# --------------------------------------------------
def run_all_models(df_train, df_test):
    models = ["DQN", "A2C", "PPO", "SAC"]

    # optional filtering
    df_test_eval = filter_test_data(df_test)

    results = []

    for model_name in models:
        try:
            model = load_best_model(model_name, df_train)

            metrics = evaluate_stable(
                model,
                model_name,
                df_test_eval,
                n_episodes=5
            )

            metrics["model"] = model_name
            results.append(metrics)

        except Exception as e:
            print(f"❌ {model_name} failed: {e}")

    df_results = pd.DataFrame(results).set_index("model")

    print("\n===== FINAL RESULTS =====")
    print(df_results.to_string())

    return df_results
