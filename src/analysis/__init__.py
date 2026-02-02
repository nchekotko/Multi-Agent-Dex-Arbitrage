"""Analysis module for multi-agent DEX arbitrage."""

from .metrics import (
    calculate_gini_coefficient,
    calculate_kl_divergence,
    calculate_symmetric_kl_divergence,
    calculate_strategy_diversity,
    calculate_sharpe_ratio,
    calculate_max_drawdown,
    calculate_win_rate,
    calculate_profit_factor,
    calculate_sortino_ratio,
    calculate_calmar_ratio,
    PerformanceMetrics,
)
from .equilibrium_analyzer import (
    EquilibriumAnalyzer,
    EquilibriumCheckResult,
    BestResponseResult,
)
from .emergent_behavior import (
    EmergentBehaviorAnalyzer,
    BehaviorPattern,
    BehaviorDetectionResult,
    AgentBehaviorProfile,
)
from .mev_simulator import (
    MEVSimulator,
    MEVStrategy,
    MEVOpportunity,
    MEVExecutionResult,
    SandwichAttack,
)

__all__ = [
    # Metrics
    "calculate_gini_coefficient",
    "calculate_kl_divergence",
    "calculate_symmetric_kl_divergence",
    "calculate_strategy_diversity",
    "calculate_sharpe_ratio",
    "calculate_max_drawdown",
    "calculate_win_rate",
    "calculate_profit_factor",
    "calculate_sortino_ratio",
    "calculate_calmar_ratio",
    "PerformanceMetrics",
    # Equilibrium
    "EquilibriumAnalyzer",
    "EquilibriumCheckResult",
    "BestResponseResult",
    # Emergent Behavior
    "EmergentBehaviorAnalyzer",
    "BehaviorPattern",
    "BehaviorDetectionResult",
    "AgentBehaviorProfile",
    # MEV
    "MEVSimulator",
    "MEVStrategy",
    "MEVOpportunity",
    "MEVExecutionResult",
    "SandwichAttack",
]
