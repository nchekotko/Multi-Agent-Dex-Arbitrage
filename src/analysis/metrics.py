"""
Analysis metrics for multi-agent DEX arbitrage.

Includes:
- Gini coefficient for profit distribution
- KL divergence for strategy diversity
- Performance metrics
"""

from typing import List, Dict, Optional, Tuple
import numpy as np
from scipy import stats


def calculate_gini_coefficient(values: List[float]) -> float:
    """
    Calculate Gini coefficient for value distribution.

    The Gini coefficient measures inequality:
    - 0 = perfect equality (all values equal)
    - 1 = perfect inequality (one has everything)

    Args:
        values: List of values (e.g., profits, portfolio values)

    Returns:
        Gini coefficient in range [0, 1]
    """
    if not values or len(values) < 2:
        return 0.0

    # Handle negative values by shifting
    arr = np.array(values, dtype=np.float64)
    min_val = arr.min()
    if min_val < 0:
        arr = arr - min_val + 1e-10  # Shift to positive

    # Sort values
    sorted_arr = np.sort(arr)
    n = len(sorted_arr)
    total = sorted_arr.sum()

    if total == 0:
        return 0.0

    # Calculate Gini using the formula
    cumsum = np.cumsum(sorted_arr)
    gini = (n + 1 - 2 * cumsum.sum() / total) / n

    return max(0.0, min(1.0, gini))


def calculate_kl_divergence(
    p: np.ndarray,
    q: np.ndarray,
    epsilon: float = 1e-10,
) -> float:
    """
    Calculate KL divergence D(P || Q).

    KL divergence measures how different distribution P is from Q.

    Args:
        p: First probability distribution
        q: Second probability distribution
        epsilon: Small value to avoid log(0)

    Returns:
        KL divergence (non-negative)
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)

    # Normalize to probability distributions
    p = p / (p.sum() + epsilon)
    q = q / (q.sum() + epsilon)

    # Add epsilon to avoid log(0)
    p = p + epsilon
    q = q + epsilon

    # Renormalize
    p = p / p.sum()
    q = q / q.sum()

    return float(stats.entropy(p, q))


def calculate_symmetric_kl_divergence(
    p: np.ndarray,
    q: np.ndarray,
) -> float:
    """
    Calculate symmetric KL divergence (Jensen-Shannon style).

    Args:
        p: First distribution
        q: Second distribution

    Returns:
        Symmetric KL divergence
    """
    kl_pq = calculate_kl_divergence(p, q)
    kl_qp = calculate_kl_divergence(q, p)
    return (kl_pq + kl_qp) / 2


def calculate_strategy_diversity(
    action_histories: Dict[str, np.ndarray],
    n_bins: int = 20,
) -> float:
    """
    Calculate overall strategy diversity using pairwise KL divergence.

    Higher values indicate more diverse strategies among agents.

    Args:
        action_histories: {agent_id: action_array}
        n_bins: Number of histogram bins for discretization

    Returns:
        Average pairwise KL divergence
    """
    agent_ids = list(action_histories.keys())
    n_agents = len(agent_ids)

    if n_agents < 2:
        return 0.0

    total_kl = 0.0
    count = 0

    for i in range(n_agents):
        for j in range(i + 1, n_agents):
            actions_i = np.asarray(action_histories[agent_ids[i]]).flatten()
            actions_j = np.asarray(action_histories[agent_ids[j]]).flatten()

            if len(actions_i) == 0 or len(actions_j) == 0:
                continue

            # Create histograms
            min_val = min(actions_i.min(), actions_j.min())
            max_val = max(actions_i.max(), actions_j.max())

            if max_val - min_val < 1e-10:
                continue

            hist_i, _ = np.histogram(
                actions_i, bins=n_bins, range=(min_val, max_val), density=True
            )
            hist_j, _ = np.histogram(
                actions_j, bins=n_bins, range=(min_val, max_val), density=True
            )

            kl = calculate_symmetric_kl_divergence(hist_i, hist_j)
            total_kl += kl
            count += 1

    return total_kl / count if count > 0 else 0.0


def calculate_sharpe_ratio(
    returns: List[float],
    risk_free_rate: float = 0.0,
) -> float:
    """
    Calculate Sharpe ratio.

    Args:
        returns: List of returns
        risk_free_rate: Risk-free rate (default 0)

    Returns:
        Sharpe ratio
    """
    if not returns or len(returns) < 2:
        return 0.0

    returns_arr = np.array(returns)
    excess_returns = returns_arr - risk_free_rate
    mean_excess = excess_returns.mean()
    std_excess = excess_returns.std()

    if std_excess < 1e-10:
        return 0.0

    return float(mean_excess / std_excess)


def calculate_max_drawdown(values: List[float]) -> Tuple[float, int, int]:
    """
    Calculate maximum drawdown.

    Args:
        values: List of portfolio values over time

    Returns:
        Tuple of (max_drawdown_percent, peak_index, trough_index)
    """
    if not values or len(values) < 2:
        return 0.0, 0, 0

    values_arr = np.array(values)
    peak = values_arr[0]
    peak_idx = 0
    max_dd = 0.0
    max_dd_peak_idx = 0
    max_dd_trough_idx = 0

    for i, val in enumerate(values_arr):
        if val > peak:
            peak = val
            peak_idx = i

        dd = (peak - val) / peak if peak > 0 else 0

        if dd > max_dd:
            max_dd = dd
            max_dd_peak_idx = peak_idx
            max_dd_trough_idx = i

    return float(max_dd), max_dd_peak_idx, max_dd_trough_idx


def calculate_win_rate(pnls: List[float]) -> float:
    """
    Calculate win rate (fraction of profitable trades/episodes).

    Args:
        pnls: List of PnL values

    Returns:
        Win rate in [0, 1]
    """
    if not pnls:
        return 0.0

    wins = sum(1 for p in pnls if p > 0)
    return wins / len(pnls)


def calculate_profit_factor(pnls: List[float]) -> float:
    """
    Calculate profit factor (gross profit / gross loss).

    Args:
        pnls: List of PnL values

    Returns:
        Profit factor (>1 is profitable)
    """
    if not pnls:
        return 0.0

    gross_profit = sum(p for p in pnls if p > 0)
    gross_loss = abs(sum(p for p in pnls if p < 0))

    if gross_loss < 1e-10:
        return float("inf") if gross_profit > 0 else 0.0

    return gross_profit / gross_loss


def calculate_sortino_ratio(
    returns: List[float],
    risk_free_rate: float = 0.0,
) -> float:
    """
    Calculate Sortino ratio (like Sharpe but only penalizes downside).

    Args:
        returns: List of returns
        risk_free_rate: Risk-free rate

    Returns:
        Sortino ratio
    """
    if not returns or len(returns) < 2:
        return 0.0

    returns_arr = np.array(returns)
    excess_returns = returns_arr - risk_free_rate
    mean_excess = excess_returns.mean()

    # Downside deviation (only negative returns)
    negative_returns = excess_returns[excess_returns < 0]
    if len(negative_returns) == 0:
        return float("inf") if mean_excess > 0 else 0.0

    downside_std = np.sqrt((negative_returns ** 2).mean())

    if downside_std < 1e-10:
        return float("inf") if mean_excess > 0 else 0.0

    return float(mean_excess / downside_std)


def calculate_calmar_ratio(
    returns: List[float],
    values: List[float],
) -> float:
    """
    Calculate Calmar ratio (return / max drawdown).

    Args:
        returns: List of returns
        values: List of portfolio values

    Returns:
        Calmar ratio
    """
    if not returns or not values:
        return 0.0

    total_return = sum(returns)
    max_dd, _, _ = calculate_max_drawdown(values)

    if max_dd < 1e-10:
        return float("inf") if total_return > 0 else 0.0

    return total_return / max_dd


class PerformanceMetrics:
    """Container for performance metrics."""

    def __init__(self, pnls: List[float], portfolio_values: Optional[List[float]] = None):
        """
        Calculate all performance metrics.

        Args:
            pnls: List of PnL values (per episode or per step)
            portfolio_values: List of portfolio values over time
        """
        self.pnls = pnls
        self.portfolio_values = portfolio_values or []

        # Calculate metrics
        self.total_pnl = sum(pnls) if pnls else 0.0
        self.mean_pnl = np.mean(pnls) if pnls else 0.0
        self.std_pnl = np.std(pnls) if pnls else 0.0
        self.min_pnl = min(pnls) if pnls else 0.0
        self.max_pnl = max(pnls) if pnls else 0.0

        self.win_rate = calculate_win_rate(pnls)
        self.profit_factor = calculate_profit_factor(pnls)
        self.sharpe_ratio = calculate_sharpe_ratio(pnls)
        self.sortino_ratio = calculate_sortino_ratio(pnls)

        if portfolio_values:
            self.max_drawdown, self.dd_peak, self.dd_trough = calculate_max_drawdown(
                portfolio_values
            )
            self.calmar_ratio = calculate_calmar_ratio(pnls, portfolio_values)
        else:
            self.max_drawdown = 0.0
            self.dd_peak = 0
            self.dd_trough = 0
            self.calmar_ratio = 0.0

    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return {
            "total_pnl": self.total_pnl,
            "mean_pnl": self.mean_pnl,
            "std_pnl": self.std_pnl,
            "min_pnl": self.min_pnl,
            "max_pnl": self.max_pnl,
            "win_rate": self.win_rate,
            "profit_factor": self.profit_factor,
            "sharpe_ratio": self.sharpe_ratio,
            "sortino_ratio": self.sortino_ratio,
            "max_drawdown": self.max_drawdown,
            "calmar_ratio": self.calmar_ratio,
        }

    def __repr__(self) -> str:
        return (
            f"PerformanceMetrics(total_pnl={self.total_pnl:.2f}, "
            f"sharpe={self.sharpe_ratio:.2f}, "
            f"win_rate={self.win_rate:.2%})"
        )
