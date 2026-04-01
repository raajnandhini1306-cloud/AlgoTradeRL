import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd


FEATURE_COLS = [
    "returns","log_returns","ma5_ratio","ma10_ratio","ma20_ratio",
    "rsi","macd_hist","bb_width","bb_position","atr_ratio",
    "volume_ratio","volatility_10",
]


class ContinuousTradingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        data: pd.DataFrame,
        initial_cash: float = 100_000,
        transaction_cost: float = 0.001,
        episode_length: int = 63,
        random_start: bool = True,
    ):
        super().__init__()

        self.data = data.reset_index(drop=True)
        self.initial_cash = initial_cash
        self.transaction_cost = transaction_cost
        self.episode_length = episode_length
        self.random_start = random_start

        # continuous action [-1,1]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

        self.state_dim = len(FEATURE_COLS) + 4
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self.state_dim,), dtype=np.float32
        )

        self._reset_state(0)

    # --------------------------------------------------
    def _reset_state(self, start):
        self.start_step = start
        self.current_step = start
        self.end_step = min(start + self.episode_length, len(self.data) - 2)

        self.cash = float(self.initial_cash)
        self.shares = 0.0
        self.entry_price = 0.0

        self.prev_portfolio_value = self.initial_cash
        self.peak_portfolio_value = self.initial_cash

        self.portfolio_history = [self.initial_cash]
        self.trade_count = 0

    # --------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        max_start = len(self.data) - self.episode_length - 2
        start = np.random.randint(0, max_start) if self.random_start else 0

        self._reset_state(start)
        return self._get_obs(), {}

    # --------------------------------------------------
    def _get_obs(self):
        row = self.data.loc[self.current_step]
        price = row["Close"]

        portfolio_value = max(self.cash + self.shares * price, 1e-9)

        market = row[FEATURE_COLS].values.astype(np.float32)

        cash_ratio = self.cash / portfolio_value
        position_ratio = (self.shares * price) / portfolio_value

        pnl = ((price - self.entry_price) / (self.entry_price + 1e-9)) if self.shares > 0 else 0
        drawdown = (portfolio_value - self.peak_portfolio_value) / (self.peak_portfolio_value + 1e-9)

        return np.clip(
            np.concatenate([market, [cash_ratio, position_ratio, pnl, drawdown]]),
            -10, 10
        )

    # --------------------------------------------------
    def step(self, action):
        action = float(action[0])
        price = float(self.data.loc[self.current_step, "Close"])

        portfolio_value = self.cash + self.shares * price

        # 🔥 smoother action → reduce overtrading
        target_position = np.clip((action + 1) / 2, 0, 1)

        target_value = target_position * portfolio_value
        current_value = self.shares * price

        delta_value = target_value - current_value

        trade_cost = 0.0
        traded = False

        # -------- BUY --------
        if delta_value > 0:
            buy_amount = min(delta_value, self.cash)
            shares_to_buy = buy_amount / price

            if shares_to_buy > 0:
                cost = shares_to_buy * price
                trade_cost = cost * self.transaction_cost

                self.cash -= (cost + trade_cost)
                self._update_entry(price, shares_to_buy)
                self.shares += shares_to_buy

                traded = True
                self.trade_count += 1

        # -------- SELL --------
        elif delta_value < 0:
            sell_amount = min(-delta_value, self.shares * price)
            shares_to_sell = sell_amount / price

            if shares_to_sell > 0:
                revenue = shares_to_sell * price
                trade_cost = revenue * self.transaction_cost

                self.cash += (revenue - trade_cost)
                self.shares -= shares_to_sell

                traded = True
                self.trade_count += 1

        # -------- NEXT STEP --------
        self.current_step += 1
        done = self.current_step >= self.end_step

        next_price = float(self.data.loc[self.current_step, "Close"])
        new_portfolio_value = self.cash + self.shares * next_price

        self.portfolio_history.append(new_portfolio_value)
        self.peak_portfolio_value = max(self.peak_portfolio_value, new_portfolio_value)

        # -------- REWARD (FIXED) --------
        portfolio_return = (new_portfolio_value - self.prev_portfolio_value) / (self.prev_portfolio_value + 1e-9)

        reward = portfolio_return
        reward += max(portfolio_return, 0) * 0.5
        # transaction penalty
        if traded:
            reward += 0.001
        reward -= trade_cost / (self.prev_portfolio_value + 1e-9)

        # drawdown penalty
        drawdown = (self.peak_portfolio_value - new_portfolio_value) / (self.peak_portfolio_value + 1e-9)
        reward -= drawdown * 0.03

        # discourage excessive trading
        if traded:
            reward -= 0.0005

        # 🔥 holding reward (VERY IMPORTANT FOR SAC)
        if self.shares > 0:
            unrealized = (next_price - price) / price
            reward += unrealized * 0.1

        self.prev_portfolio_value = new_portfolio_value

        reward = np.clip(reward * 10, -1, 1)

        return self._get_obs(), float(reward), done, False, {}

    # --------------------------------------------------
    def _update_entry(self, price, shares):
        if self.shares == 0:
            self.entry_price = price
        else:
            total = self.shares + shares
            self.entry_price = (
                (self.entry_price * self.shares + price * shares) / total
            )

    # --------------------------------------------------
    def get_metrics(self):
        values = np.array(self.portfolio_history)

        returns = np.diff(values) / (values[:-1] + 1e-9)

        total_return = (values[-1] - values[0]) / values[0] * 100
        sharpe = np.mean(returns) / (np.std(returns) + 1e-9) * np.sqrt(252)

        running_max = np.maximum.accumulate(values)
        drawdown = np.min((values - running_max) / running_max) * 100

        return {
            "total_return": round(total_return, 4),
            "sharpe_ratio": round(sharpe, 4),
            "max_drawdown": round(drawdown, 4),
            "final_value": round(values[-1], 2),
            "n_trades": self.trade_count,
        }
