"""
dqn_diagnostic.py
-----------------
Diagnoses why DQN is not trading.
Run from project root:  python dqn_diagnostic.py
"""

import os
import sys
import numpy as np
import pandas as pd
import torch

sys.path.append(os.path.abspath("."))

from env.trading_env import TradingEnv
from agent.dqn_agent import DQNAgent

# --------------------------------------------------
# Load data + model
# --------------------------------------------------
print("\n" + "="*60)
print("  DQN Diagnostic")
print("="*60)

df_train = pd.read_csv("data/AAPL_train.csv", index_col="Date", parse_dates=True)
df_val   = pd.read_csv("data/AAPL_val.csv",   index_col="Date", parse_dates=True)
df_test  = pd.read_csv("data/AAPL_test.csv",  index_col="Date", parse_dates=True)

env = TradingEnv(df_test, initial_cash=100_000, random_start=False)

agent = DQNAgent(
    state_dim  = env.observation_space.shape[0],
    action_dim = env.action_space.n,
)

ckpt = "results/checkpoints/dqn_final.pt"
if not os.path.exists(ckpt):
    print(f"ERROR: checkpoint not found at {ckpt}")
    sys.exit(1)

agent.load(ckpt)
print(f"\nLoaded: {ckpt}")
print(f"Epsilon after training: {agent.epsilon:.6f}")
print(f"State dim: {env.observation_space.shape[0]}")
print(f"Action dim: {env.action_space.n}")

ACTION_NAMES = {0: "STRONG_SELL", 1: "SELL_HALF", 2: "HOLD", 3: "BUY_HALF", 4: "STRONG_BUY"}

# --------------------------------------------------
# 1. Q-value inspection — what does the network output?
# --------------------------------------------------
print("\n" + "-"*60)
print("1. Q-VALUES FOR FIRST 10 STATES (epsilon=0)")
print("-"*60)

obs, _ = env.reset()
agent.epsilon = 0.0

action_counts = {i: 0 for i in range(env.action_space.n)}

for i in range(10):
    state_t = torch.FloatTensor(obs).unsqueeze(0).to(agent.device)
    with torch.no_grad():
        q_vals = agent.policy_net(state_t).cpu().numpy()[0]

    chosen = int(np.argmax(q_vals))
    action_counts[chosen] += 1

    print(f"  Step {i:>2} | Q-values: "
          + "  ".join([f"{ACTION_NAMES[a]}={q_vals[a]:+.4f}" for a in range(len(q_vals))])
          + f"  → chose: {ACTION_NAMES[chosen]}")

    obs, _, done, _, _ = env.step(chosen)
    if done:
        obs, _ = env.reset()

# --------------------------------------------------
# 2. Action distribution — what action does it pick most?
# --------------------------------------------------
print("\n" + "-"*60)
print("2. ACTION DISTRIBUTION OVER 200 STEPS (epsilon=0)")
print("-"*60)

obs, _ = env.reset()
agent.epsilon = 0.0
action_counts = {i: 0 for i in range(env.action_space.n)}

for _ in range(200):
    state_t = torch.FloatTensor(obs).unsqueeze(0).to(agent.device)
    with torch.no_grad():
        q_vals = agent.policy_net(state_t).cpu().numpy()[0]
    chosen = int(np.argmax(q_vals))
    action_counts[chosen] += 1
    obs, _, done, _, _ = env.step(chosen)
    if done:
        obs, _ = env.reset()

total = sum(action_counts.values())
print(f"  {'Action':<15} {'Count':>6}  {'Pct':>6}")
print(f"  {'-'*30}")
for a, count in action_counts.items():
    bar = "█" * int(count / total * 30)
    print(f"  {ACTION_NAMES[a]:<15} {count:>6}  {count/total*100:>5.1f}%  {bar}")

# --------------------------------------------------
# 3. Q-value range — are all Q-values collapsed to same value?
# --------------------------------------------------
print("\n" + "-"*60)
print("3. Q-VALUE STATISTICS OVER 500 STATES")
print("-"*60)

obs, _ = env.reset()
all_q = []

for _ in range(500):
    state_t = torch.FloatTensor(obs).unsqueeze(0).to(agent.device)
    with torch.no_grad():
        q_vals = agent.policy_net(state_t).cpu().numpy()[0]
    all_q.append(q_vals)
    action = int(np.argmax(q_vals))
    obs, _, done, _, _ = env.step(action)
    if done:
        obs, _ = env.reset()

all_q = np.array(all_q)
print(f"  {'Action':<15} {'Mean Q':>8}  {'Std Q':>8}  {'Min Q':>8}  {'Max Q':>8}")
print(f"  {'-'*55}")
for a in range(env.action_space.n):
    print(f"  {ACTION_NAMES[a]:<15} "
          f"{all_q[:,a].mean():>8.4f}  "
          f"{all_q[:,a].std():>8.4f}  "
          f"{all_q[:,a].min():>8.4f}  "
          f"{all_q[:,a].max():>8.4f}")

q_spread = all_q.max(axis=1) - all_q.min(axis=1)
print(f"\n  Q-value spread per state (max-min):")
print(f"    Mean spread : {q_spread.mean():.6f}")
print(f"    Max spread  : {q_spread.max():.6f}")
print(f"    Min spread  : {q_spread.min():.6f}")

if q_spread.mean() < 0.01:
    print("\n  *** DIAGNOSIS: Q-values are collapsed — all actions look the same ***")
    print("  *** The network has not learned to differentiate actions           ***")
elif action_counts[2] / total > 0.8:
    print("\n  *** DIAGNOSIS: Network always picks HOLD ***")
    print("  *** HOLD has the highest Q-value in nearly all states ***")
else:
    print("\n  *** Network is making varied decisions — issue may be in eval loop ***")

# --------------------------------------------------
# 4. Epsilon check — is it actually 0 during eval?
# --------------------------------------------------
print("\n" + "-"*60)
print("4. EPSILON CHECK")
print("-"*60)
print(f"  Stored epsilon  : {agent.epsilon:.6f}")
print(f"  epsilon_min     : {agent.epsilon_min:.6f}")

if agent.epsilon > 0.1:
    print("  *** DIAGNOSIS: Epsilon is still high — agent is mostly random ***")
    print("  *** Training did not run long enough to decay epsilon          ***")
else:
    print("  Epsilon looks fine — not a random exploration issue")

# --------------------------------------------------
# 5. Replay buffer check — did training actually happen?
# --------------------------------------------------
print("\n" + "-"*60)
print("5. NETWORK WEIGHT CHECK")
print("-"*60)

policy_weights = [p.data.clone() for p in agent.policy_net.parameters()]
target_weights = [p.data.clone() for p in agent.target_net.parameters()]

weight_diff = sum(
    (pw - tw).abs().mean().item()
    for pw, tw in zip(policy_weights, target_weights)
)
print(f"  Mean abs diff between policy and target net: {weight_diff:.6f}")

if weight_diff < 1e-6:
    print("  *** DIAGNOSIS: Policy and target networks are identical ***")
    print("  *** Target network was never updated — training may not have run ***")
else:
    print("  Networks have diverged — training did run")

# --------------------------------------------------
# 6. Force-trade test — what happens if we override HOLD?
# --------------------------------------------------
print("\n" + "-"*60)
print("6. FORCED TRADE TEST (ignoring policy, using rule-based logic)")
print("-"*60)

env2   = TradingEnv(df_test, initial_cash=100_000, random_start=False)
obs, _ = env2.reset()
done   = False
step   = 0

while not done:
    # Simple rule: buy on even steps, sell on odd steps
    action = 4 if step % 20 == 0 else (0 if step % 20 == 10 else 2)
    obs, _, done, _, _ = env2.step(action)
    step += 1

metrics = env2.get_metrics()
print(f"  Rule-based return : {metrics['total_return']:+.4f}%")
print(f"  Rule-based trades : {metrics['n_trades']}")
print(f"  Rule-based Sharpe : {metrics['sharpe_ratio']:.4f}")

if metrics['n_trades'] > 0:
    print("\n  *** Environment is working fine — problem is in DQN policy ***")
else:
    print("\n  *** DIAGNOSIS: Environment itself may have a bug ***")

print("\n" + "="*60)
print("  Diagnostic complete")
print("="*60 + "\n")