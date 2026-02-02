"""
Visualization utilities for multi-agent DEX arbitrage.

Provides plotting functions for:
- Training curves
- Agent performance
- Market dynamics
- Equilibrium analysis
"""

from typing import Dict, List, Optional, Any, Tuple
import numpy as np

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.figure import Figure
    import seaborn as sns

    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    plt = None
    sns = None


def check_matplotlib():
    """Check if matplotlib is available."""
    if not MATPLOTLIB_AVAILABLE:
        raise ImportError(
            "Matplotlib is required for visualization. "
            "Install with: pip install matplotlib seaborn"
        )


def plot_training_curves(
    training_results: List[Dict],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 8),
) -> Optional["Figure"]:
    """
    Plot training curves from RLlib results.

    Args:
        training_results: List of training iteration results
        save_path: Path to save figure
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    check_matplotlib()

    fig, axes = plt.subplots(2, 2, figsize=figsize)

    # Episode reward mean
    ax = axes[0, 0]
    rewards = [r.get("episode_reward_mean", 0) for r in training_results]
    timesteps = [r.get("timesteps_total", i) for i, r in enumerate(training_results)]
    ax.plot(timesteps, rewards, label="Mean Reward")

    if "episode_reward_min" in training_results[0]:
        reward_min = [r.get("episode_reward_min", 0) for r in training_results]
        reward_max = [r.get("episode_reward_max", 0) for r in training_results]
        ax.fill_between(timesteps, reward_min, reward_max, alpha=0.3)

    ax.set_xlabel("Timesteps")
    ax.set_ylabel("Episode Reward")
    ax.set_title("Training Progress")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Policy rewards
    ax = axes[0, 1]
    policy_rewards = {}
    for r in training_results:
        for policy_id, reward in r.get("policy_reward_mean", {}).items():
            if policy_id not in policy_rewards:
                policy_rewards[policy_id] = []
            policy_rewards[policy_id].append(reward)

    for policy_id, rewards in policy_rewards.items():
        ax.plot(rewards, label=policy_id)

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Policy Reward")
    ax.set_title("Per-Policy Rewards")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Custom metrics (PnL)
    ax = axes[1, 0]
    if training_results and "custom_metrics" in training_results[0]:
        pnl_mean = [r.get("custom_metrics", {}).get("total_pnl_mean", 0) for r in training_results]
        ax.plot(pnl_mean, label="Total PnL", color="green")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("PnL ($)")
    ax.set_title("Total PnL Over Training")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Gini coefficient
    ax = axes[1, 1]
    if training_results and "custom_metrics" in training_results[0]:
        gini = [r.get("custom_metrics", {}).get("portfolio_gini_mean", 0) for r in training_results]
        ax.plot(gini, label="Gini", color="orange")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Gini Coefficient")
    ax.set_title("Portfolio Inequality")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_agent_comparison(
    agent_results: Dict[str, Dict[str, float]],
    metrics: List[str] = None,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 6),
) -> Optional["Figure"]:
    """
    Plot comparison of agent performance.

    Args:
        agent_results: {agent_id: {metric: value}}
        metrics: Metrics to plot
        save_path: Path to save
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    check_matplotlib()

    if metrics is None:
        metrics = ["mean_pnl", "win_rate", "mean_trades"]

    fig, axes = plt.subplots(1, len(metrics), figsize=figsize)
    if len(metrics) == 1:
        axes = [axes]

    agent_ids = list(agent_results.keys())
    x = np.arange(len(agent_ids))
    width = 0.6

    for idx, metric in enumerate(metrics):
        ax = axes[idx]
        values = [agent_results[aid].get(metric, 0) for aid in agent_ids]

        colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(agent_ids)))
        bars = ax.bar(x, values, width, color=colors)

        ax.set_xlabel("Agent")
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.set_title(f"{metric.replace('_', ' ').title()} by Agent")
        ax.set_xticks(x)
        ax.set_xticklabels(agent_ids, rotation=45, ha="right")
        ax.grid(True, alpha=0.3, axis="y")

        # Add value labels
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.annotate(
                f"{val:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_pnl_distribution(
    pnls: Dict[str, List[float]],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 6),
) -> Optional["Figure"]:
    """
    Plot PnL distribution for each agent.

    Args:
        pnls: {agent_id: [pnl_values]}
        save_path: Path to save
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    check_matplotlib()

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Histogram
    ax = axes[0]
    for agent_id, values in pnls.items():
        ax.hist(values, bins=30, alpha=0.5, label=agent_id)
    ax.set_xlabel("PnL ($)")
    ax.set_ylabel("Frequency")
    ax.set_title("PnL Distribution")
    ax.legend()
    ax.axvline(x=0, color="red", linestyle="--", alpha=0.5)
    ax.grid(True, alpha=0.3)

    # Box plot
    ax = axes[1]
    data = [pnls[aid] for aid in pnls.keys()]
    labels = list(pnls.keys())
    bp = ax.boxplot(data, labels=labels, patch_artist=True)

    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(labels)))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)

    ax.set_xlabel("Agent")
    ax.set_ylabel("PnL ($)")
    ax.set_title("PnL Box Plot")
    ax.axhline(y=0, color="red", linestyle="--", alpha=0.5)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_utility_surface(
    x: np.ndarray,
    y: np.ndarray,
    utility: np.ndarray,
    xlabel: str = "Action Dim 1",
    ylabel: str = "Action Dim 2",
    title: str = "Utility Surface",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 8),
) -> Optional["Figure"]:
    """
    Plot utility surface for equilibrium analysis.

    Args:
        x: X-axis values
        y: Y-axis values
        utility: 2D utility array
        xlabel: X-axis label
        ylabel: Y-axis label
        title: Plot title
        save_path: Path to save
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    check_matplotlib()

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Heatmap
    ax = axes[0]
    im = ax.imshow(utility.T, origin="lower", aspect="auto",
                   extent=[x.min(), x.max(), y.min(), y.max()],
                   cmap="viridis")
    plt.colorbar(im, ax=ax, label="Utility")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title} (Heatmap)")

    # Find and mark maximum
    max_idx = np.unravel_index(np.argmax(utility), utility.shape)
    ax.scatter(x[max_idx[0]], y[max_idx[1]], color="red", marker="*", s=200, label="Maximum")
    ax.legend()

    # Contour
    ax = axes[1]
    X, Y = np.meshgrid(x, y)
    cs = ax.contourf(X, Y, utility.T, levels=20, cmap="viridis")
    plt.colorbar(cs, ax=ax, label="Utility")
    ax.contour(X, Y, utility.T, levels=10, colors="white", alpha=0.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title} (Contour)")
    ax.scatter(x[max_idx[0]], y[max_idx[1]], color="red", marker="*", s=200)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_behavior_patterns(
    patterns: List[Dict[str, Any]],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 6),
) -> Optional["Figure"]:
    """
    Plot detected behavior patterns.

    Args:
        patterns: List of {pattern, confidence} dicts
        save_path: Path to save
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    check_matplotlib()

    fig, ax = plt.subplots(figsize=figsize)

    pattern_names = [p["pattern"] for p in patterns]
    confidences = [p["confidence"] for p in patterns]

    colors = plt.cm.RdYlGn(np.array(confidences))
    bars = ax.barh(pattern_names, confidences, color=colors)

    ax.set_xlabel("Confidence")
    ax.set_ylabel("Behavior Pattern")
    ax.set_title("Detected Behavior Patterns")
    ax.set_xlim(0, 1)
    ax.grid(True, alpha=0.3, axis="x")

    # Add value labels
    for bar, conf in zip(bars, confidences):
        width = bar.get_width()
        ax.annotate(
            f"{conf:.2f}",
            xy=(width, bar.get_y() + bar.get_height() / 2),
            xytext=(3, 0),
            textcoords="offset points",
            ha="left",
            va="center",
        )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_pool_dynamics(
    pool_history: List[Dict[str, Dict]],
    pool_name: str,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 8),
) -> Optional["Figure"]:
    """
    Plot pool dynamics over time.

    Args:
        pool_history: List of pool states over time
        pool_name: Name of pool to plot
        save_path: Path to save
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    check_matplotlib()

    fig, axes = plt.subplots(2, 2, figsize=figsize)

    steps = range(len(pool_history))

    # Extract data
    prices = []
    reserve_a = []
    reserve_b = []
    k_values = []

    for state in pool_history:
        pool_state = state.get("pool_states", {}).get(pool_name, {})
        prices.append(pool_state.get("price_a_in_b", 0))
        reserve_a.append(pool_state.get("reserve_a", 0))
        reserve_b.append(pool_state.get("reserve_b", 0))
        k_values.append(pool_state.get("k", 0))

    # Price
    ax = axes[0, 0]
    ax.plot(steps, prices, color="blue")
    ax.set_xlabel("Step")
    ax.set_ylabel("Price")
    ax.set_title(f"{pool_name}: Price Over Time")
    ax.grid(True, alpha=0.3)

    # Reserves
    ax = axes[0, 1]
    ax.plot(steps, reserve_a, label="Reserve A", color="green")
    ax.plot(steps, reserve_b, label="Reserve B", color="orange")
    ax.set_xlabel("Step")
    ax.set_ylabel("Reserve")
    ax.set_title(f"{pool_name}: Reserves")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # K constant
    ax = axes[1, 0]
    ax.plot(steps, k_values, color="purple")
    ax.set_xlabel("Step")
    ax.set_ylabel("K")
    ax.set_title(f"{pool_name}: Constant Product K")
    ax.grid(True, alpha=0.3)

    # Liquidity change
    ax = axes[1, 1]
    if len(k_values) > 1:
        k_changes = np.diff(k_values) / np.array(k_values[:-1]) * 100
        ax.bar(range(len(k_changes)), k_changes, color="teal", alpha=0.7)
    ax.set_xlabel("Step")
    ax.set_ylabel("K Change (%)")
    ax.set_title(f"{pool_name}: Liquidity Changes")
    ax.axhline(y=0, color="red", linestyle="--", alpha=0.5)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.suptitle(f"Pool Dynamics: {pool_name}", y=1.02)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def create_summary_dashboard(
    training_results: List[Dict],
    eval_results: Dict[str, Any],
    behavior_analysis: Dict[str, Any],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (16, 12),
) -> Optional["Figure"]:
    """
    Create comprehensive summary dashboard.

    Args:
        training_results: Training iteration results
        eval_results: Evaluation results
        behavior_analysis: Behavior analysis results
        save_path: Path to save
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    check_matplotlib()

    fig = plt.figure(figsize=figsize)

    # Training curve (top left)
    ax1 = fig.add_subplot(2, 3, 1)
    rewards = [r.get("episode_reward_mean", 0) for r in training_results]
    ax1.plot(rewards)
    ax1.set_title("Training Progress")
    ax1.set_xlabel("Iteration")
    ax1.set_ylabel("Mean Reward")
    ax1.grid(True, alpha=0.3)

    # Agent PnL comparison (top middle)
    ax2 = fig.add_subplot(2, 3, 2)
    if "agent_results" in eval_results:
        agents = list(eval_results["agent_results"].keys())
        pnls = [eval_results["agent_results"][a].get("mean_pnl", 0) for a in agents]
        colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(agents)))
        ax2.bar(agents, pnls, color=colors)
        ax2.set_title("Agent PnL Comparison")
        ax2.set_ylabel("Mean PnL ($)")
        ax2.tick_params(axis="x", rotation=45)
    ax2.grid(True, alpha=0.3, axis="y")

    # Win rates (top right)
    ax3 = fig.add_subplot(2, 3, 3)
    if "agent_results" in eval_results:
        win_rates = [eval_results["agent_results"][a].get("win_rate", 0) for a in agents]
        ax3.bar(agents, win_rates, color="green", alpha=0.7)
        ax3.set_title("Win Rates")
        ax3.set_ylabel("Win Rate")
        ax3.set_ylim(0, 1)
        ax3.tick_params(axis="x", rotation=45)
    ax3.grid(True, alpha=0.3, axis="y")

    # Behavior patterns (bottom left)
    ax4 = fig.add_subplot(2, 3, 4)
    if "all_patterns" in behavior_analysis:
        patterns = behavior_analysis["all_patterns"]
        pattern_names = [p["pattern"] for p in patterns]
        confidences = [p["confidence"] for p in patterns]
        ax4.barh(pattern_names, confidences, color="orange")
        ax4.set_title("Behavior Patterns")
        ax4.set_xlabel("Confidence")
        ax4.set_xlim(0, 1)
    ax4.grid(True, alpha=0.3, axis="x")

    # Summary text (bottom middle)
    ax5 = fig.add_subplot(2, 3, 5)
    ax5.axis("off")

    summary_text = "Summary Statistics\n" + "=" * 30 + "\n"
    if "overall" in eval_results:
        overall = eval_results["overall"]
        summary_text += f"Total Mean PnL: ${overall.get('total_mean_pnl', 0):.2f}\n"
        summary_text += f"Mean Gini: {overall.get('mean_gini', 0):.3f}\n"

    if behavior_analysis:
        summary_text += f"\nDominant Pattern: {behavior_analysis.get('dominant_pattern', 'N/A')}\n"
        summary_text += f"Pattern Confidence: {behavior_analysis.get('dominant_confidence', 0):.2f}\n"

    ax5.text(0.1, 0.9, summary_text, transform=ax5.transAxes,
             fontsize=10, verticalalignment="top", fontfamily="monospace")

    # Agent strategies (bottom right)
    ax6 = fig.add_subplot(2, 3, 6)
    if "agent_profiles" in behavior_analysis:
        profiles = behavior_analysis["agent_profiles"]
        strategies = [p.get("strategy", "unknown") for p in profiles.values()]
        unique, counts = np.unique(strategies, return_counts=True)
        ax6.pie(counts, labels=unique, autopct="%1.1f%%", colors=plt.cm.Set3.colors)
        ax6.set_title("Strategy Distribution")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig
