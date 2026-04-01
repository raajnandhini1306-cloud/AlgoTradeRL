import os
import numpy as np
import pandas as pd
from stable_baselines3 import A2C, PPO, SAC
from stable_baselines3.common.callbacks import (
    CheckpointCallback,
    EvalCallback,
    CallbackList,
)
from env.trading_env import TradingEnv
from env.continuous_trading_env import ContinuousTradingEnv
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor


# --------------------------------------------------
# ✅ FINAL MODEL CONFIGS (REALISTIC + STABLE)
# --------------------------------------------------
MODEL_CONFIGS = {

    "A2C": dict(
        policy="MlpPolicy",
        learning_rate=1e-3,           # 🔥 faster learning
        n_steps=64,
        gamma=0.98,                   # slightly reactive
        ent_coef=0.02,                # more exploration
        policy_kwargs=dict(net_arch=[128, 128]),
        verbose=0,
    ),

    "PPO": dict(
        policy="MlpPolicy",
        learning_rate=2e-4,           # 🔥 faster than before
        n_steps=512,                  # better advantage estimation
        batch_size=128,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.05,                # 🔥 more exploration
        clip_range=0.3,               # less restrictive
        policy_kwargs=dict(net_arch=[256, 256]),
        verbose=0,
    ),

    "SAC": dict(
        policy="MlpPolicy",
        learning_rate=7e-4,
        buffer_size=300_000,
        batch_size=256,
        gamma=0.98,
        tau=0.01,
        train_freq=128,
        gradient_steps=128,
        ent_coef="auto",
        learning_starts=1000,
        policy_kwargs=dict(net_arch=[128, 128]),
        verbose=0,
    ),
}



# --------------------------------------------------
# make_env
# --------------------------------------------------
def make_env(model_name, data, initial_cash):
    def _init():
        if model_name.upper() == "SAC":
            env = ContinuousTradingEnv(data, initial_cash=initial_cash)
        else:
            env = TradingEnv(data, initial_cash=initial_cash)

        return Monitor(env)

    env = DummyVecEnv([_init])

    # ✅ Normalize ONLY for SAC
    if model_name.upper() == "SAC":
        env = VecNormalize(
            env,
            norm_obs=True,
            norm_reward=True,
            clip_obs=10.0
        )

    return env


# --------------------------------------------------
# make_model
# --------------------------------------------------
def make_model(
    model_name: str,
    train_data: pd.DataFrame,
    device: str = "auto",
    initial_cash: float = 100_000,
    seed: int = 42,
):
    model_name = model_name.upper()

    if model_name not in MODEL_CONFIGS:
        raise ValueError(f"Unknown model '{model_name}'")

    env = make_env(model_name, train_data, initial_cash)

    config = {**MODEL_CONFIGS[model_name], "device": device, "seed": seed}

    model_cls = {"A2C": A2C, "PPO": PPO, "SAC": SAC}[model_name]

    model = model_cls(env=env, **config)

    print(f"[{model_name}] Model created")

    return model


# --------------------------------------------------
# train_model
# --------------------------------------------------
def train_model(
    model,
    total_timesteps: int = 250_000,   # realistic range
    val_data: pd.DataFrame = None,
    checkpoint_dir: str = "results/checkpoints",
    log_dir: str = "results/logs",
    initial_cash: float = 100_000,
):
    model_name = type(model).__name__
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    callbacks = []

    # checkpoint
    checkpoint_cb = CheckpointCallback(
        save_freq=50_000,
        save_path=os.path.join(checkpoint_dir, model_name),
        name_prefix=model_name.lower(),
        save_replay_buffer=(model_name == "SAC"),
        verbose=1,
    )
    callbacks.append(checkpoint_cb)

    # evaluation
    if val_data is not None:
        eval_env = make_env(model_name, val_data, initial_cash)

        eval_cb = EvalCallback(
            eval_env,
            best_model_save_path=os.path.join(checkpoint_dir, model_name, "best"),
            log_path=os.path.join(log_dir, model_name),
            eval_freq=10_000,
            n_eval_episodes=3,   # 🔥 better stability
            deterministic=True,
            verbose=1,
        )
        callbacks.append(eval_cb)

    print(f"\n[{model_name}] Training for {total_timesteps:,} timesteps...")

    model.learn(
        total_timesteps=total_timesteps,
        callback=CallbackList(callbacks),
        tb_log_name=model_name,
        reset_num_timesteps=True,
    )

    # ✅ SAVE NORMALIZATION (CRITICAL)
    if isinstance(model.get_env(), VecNormalize):
        norm_path = os.path.join(checkpoint_dir, model_name, "vec_normalize.pkl")
        model.get_env().save(norm_path)
        print(f"[{model_name}] Saved normalization → {norm_path}")

    print(f"[{model_name}] Training complete.")

    return model


# --------------------------------------------------
# evaluate_model
# --------------------------------------------------
def evaluate_model(
    model,
    test_data,
    initial_cash: float = 100_000,
    deterministic: bool = True,
):
    import os
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    model_name = type(model).__name__

    # --------------------------------------------------
    # create correct env
    # --------------------------------------------------
    if model_name == "SAC":
        env = DummyVecEnv([
            lambda: ContinuousTradingEnv(test_data, initial_cash=initial_cash)
        ])
    else:
        env = DummyVecEnv([
            lambda: TradingEnv(test_data, initial_cash=initial_cash)
        ])

    # --------------------------------------------------
    # 🔥 FIX: load normalization properly
    # --------------------------------------------------
    if model_name == "SAC":
        norm_path = os.path.join("results/checkpoints", "SAC", "vec_normalize.pkl")

        if os.path.exists(norm_path):
            env = VecNormalize.load(norm_path, env)
            env.training = False
            env.norm_reward = False

    # --------------------------------------------------
    # reset
    # --------------------------------------------------
    obs = env.reset()

    # 🔥 FIX: done must be array
    done = [False]

    while not done[0]:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, _, done, _ = env.step(action)

    # --------------------------------------------------
    # 🔥 FIX: unwrap env correctly
    # --------------------------------------------------
    if isinstance(env, VecNormalize):
        base_env = env.venv.envs[0]
    else:
        base_env = env.envs[0]

    metrics = base_env.get_metrics()
    metrics["model"] = model_name

    return metrics


# --------------------------------------------------
# save / load
# --------------------------------------------------
def save_model(model, path: str):
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    model.save(path)


def load_model(model_name: str, path: str, train_data: pd.DataFrame, device: str = "auto"):
    model_name = model_name.upper()
    model_cls = {"A2C": A2C, "PPO": PPO, "SAC": SAC}[model_name]

    env = make_env(model_name, train_data, initial_cash=100_000)

    model = model_cls.load(path, env=env, device=device)

    return model


# --------------------------------------------------
# compare_models
# --------------------------------------------------
def compare_models(
    models_dict: dict,
    test_data: pd.DataFrame,
    initial_cash: float = 100_000,
):
    results = []

    for name, model in models_dict.items():
        print(f"Evaluating {name}...")
        metrics = evaluate_model(model, test_data, initial_cash)
        results.append(metrics)

    df_results = pd.DataFrame(results).set_index("model")

    print("\n===== Model Comparison =====")
    print(df_results.to_string())

    return df_results
