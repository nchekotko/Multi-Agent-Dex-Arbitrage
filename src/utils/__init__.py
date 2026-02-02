"""Utilities module for multi-agent DEX arbitrage."""

from .logging import ExperimentLogger, SimpleLogger, create_logger

__all__ = [
    "ExperimentLogger",
    "SimpleLogger",
    "create_logger",
]

# Visualization imports are optional (require matplotlib)
try:
    from .visualization import (
        plot_training_curves,
        plot_agent_comparison,
        plot_pnl_distribution,
        plot_utility_surface,
        plot_behavior_patterns,
        plot_pool_dynamics,
        create_summary_dashboard,
    )

    __all__.extend([
        "plot_training_curves",
        "plot_agent_comparison",
        "plot_pnl_distribution",
        "plot_utility_surface",
        "plot_behavior_patterns",
        "plot_pool_dynamics",
        "create_summary_dashboard",
    ])
except ImportError:
    pass
