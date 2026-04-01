import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd


FEATURE_COLS = [
    "returns","log_returns","ma5_ratio","ma10_ratio","ma20_ratio",
    "rsi","macd_hist","bb_width","bb_position","atr_ratio",
    "volume_ratio","volatility_10",
]


class TradingEnv(gym.Env):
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

        # 0 SELL ALL | 1 SELL HALF | 2 HOLD | 3 BUY HALF | 4 BUY ALL
        self.action_space = spaces.Discrete(5)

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

        self.trade_log = []
        self.portfolio_history = [self.initial_cash]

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
        price = float(self.data.loc[self.current_step, "Close"])
        traded = False
        trade_cost = 0.0
        realised_pnl = 0.0

        # -------- ACTION LOGIC --------
        if action == 0 and self.shares > 0:  # SELL ALL
            trade_cost = self.transaction_cost * self.shares * price
            self.cash += self.shares * price - trade_cost
            realised_pnl = (price - self.entry_price) * self.shares
            self.shares = 0
            traded = True

        elif action == 1 and self.shares > 0:  # SELL HALF
            sell = max(1, int(self.shares * 0.5))
            trade_cost = self.transaction_cost * sell * price
            self.cash += sell * price - trade_cost
            realised_pnl = (price - self.entry_price) * sell
            self.shares -= sell
            traded = True

        elif action == 3 and self.cash > 0:  # BUY HALF
            buy_amt = self.cash * 0.5
            max_affordable = buy_amt / (price * (1 + self.transaction_cost))
            shares = int(max_affordable)

            if shares > 0:
                trade_cost = self.transaction_cost * shares * price
                self.cash -= shares * price + trade_cost
                self._update_entry(price, shares)
                self.shares += shares
                traded = True
        elif action == 4 and self.cash > 0:  # BUY ALL
            max_affordable = self.cash / (price * (1 + self.transaction_cost))
            shares = int(max_affordable)

            if shares > 0:
                trade_cost = self.transaction_cost * shares * price
                self.cash -= shares * price + trade_cost
                self._update_entry(price, shares)
                self.shares += shares
                traded = True

        # log trade
        if action != 2:
            self.trade_log.append((self.current_step, action, price))

        # -------- NEXT STEP --------
        self.current_step += 1
        done = self.current_step >= self.end_step

        next_price = float(self.data.loc[self.current_step, "Close"])
        portfolio_value = self.cash + self.shares * next_price

        self.portfolio_history.append(portfolio_value)

        # update peak
        self.peak_portfolio_value = max(self.peak_portfolio_value, portfolio_value)

        # -------- REWARD --------
        portfolio_return = (portfolio_value - self.prev_portfolio_value) / (self.prev_portfolio_value + 1e-9)

        reward = portfolio_return
        reward += max(portfolio_return, 0) * 0.5
        # penalize transaction cost
        if traded:
            reward += 0.001 
        if not traded:
            reward -= 0.0005
        reward -= trade_cost / (self.prev_portfolio_value + 1e-9)

        # reward good exits
        reward += realised_pnl / (self.prev_portfolio_value + 1e-9)

        # drawdown penalty
        drawdown = (self.peak_portfolio_value - portfolio_value) / (self.peak_portfolio_value + 1e-9)
        reward -= drawdown * 0.03

        # discourage overtrading
        if action != 2:
            reward -= 0.0005

        # reward holding good positions
        if self.shares > 0:
            unrealized = (next_price - price) / price
            reward += unrealized * 0.1

        self.prev_portfolio_value = portfolio_value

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
            "n_trades": len(self.trade_log),
        }

