import pandas as pd
from agent.rl_models import load_model, evaluate_model
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from env.trading_env import TradingEnv
from env.continuous_trading_env import ContinuousTradingEnv
import os
# load data
df_train = pd.read_csv("data/AAPL_train.csv", index_col="Date", parse_dates=True)
df_test  = pd.read_csv("data/AAPL_test.csv", index_col="Date", parse_dates=True)

models = ["DQN", "A2C", "PPO", "SAC"]

results = []

for model_name in models:
    print(f"\nEvaluating {model_name}...")

    if model_name == "DQN":
        from agent.dqn_agent import DQNAgent
        from env.trading_env import TradingEnv

        env = TradingEnv(df_train)
        agent = DQNAgent(
            state_dim=env.observation_space.shape[0],
            action_dim=env.action_space.n,
        )
        agent.load("results/checkpoints/dqn_final.pt")

        from train_all import _eval_dqn
        metrics = _eval_dqn(agent, df_test, 100000)

    else:
        
        # load model
        model = load_model(
            model_name,
            f"results/checkpoints/{model_name.lower()}_final",
            df_train
        )

        # --------------------------------------------------
        # 🔥 CREATE EVAL ENV
        # --------------------------------------------------
        if model_name == "SAC":
            env = DummyVecEnv([lambda: ContinuousTradingEnv(df_test, initial_cash=100000)])
        else:
            env = DummyVecEnv([lambda: TradingEnv(df_test, initial_cash=100000)])

        # 🔥 LOAD NORMALIZATION FOR SAC
        if model_name == "SAC":
            norm_path = "results/checkpoints/SAC/vec_normalize.pkl"
            if os.path.exists(norm_path):
                env = VecNormalize.load(norm_path, env)
                env.training = False
                env.norm_reward = False

        # 🔥 CRITICAL FIX: attach env to model
        model.set_env(env)

        # --------------------------------------------------
        # RUN EPISODE
        # --------------------------------------------------
        obs = env.reset()
        done = [False]

        while not done[0]:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done, _ = env.step(action)

        # unwrap env
        if isinstance(env, VecNormalize):
            base_env = env.venv.envs[0]
        else:
            base_env = env.envs[0]

        metrics = base_env.get_metrics()


    metrics["model"] = model_name
    results.append(metrics)

# print results
import pandas as pd
df = pd.DataFrame(results).set_index("model")
print("\n===== FINAL RESULTS =====")
print(df.to_string())

