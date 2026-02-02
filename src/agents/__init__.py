"""Agents module for multi-agent DEX arbitrage."""

from .policy_utils import (
    default_policy_mapping_fn,
    shared_policy_mapping_fn,
    grouped_policy_mapping_fn,
    get_policy_mapping_fn,
    create_policy_specs,
    get_policies_to_train,
    calculate_policy_diversity,
)
from .rl_trainer import MultiAgentDEXTrainer, quick_train
from .independent_agent import (
    SingleAgentDEXEnv,
    RandomAgent,
    GreedyAgent,
    ConservativeAgent,
    run_baseline_evaluation,
)

__all__ = [
    "default_policy_mapping_fn",
    "shared_policy_mapping_fn",
    "grouped_policy_mapping_fn",
    "get_policy_mapping_fn",
    "create_policy_specs",
    "get_policies_to_train",
    "calculate_policy_diversity",
    "MultiAgentDEXTrainer",
    "quick_train",
    "SingleAgentDEXEnv",
    "RandomAgent",
    "GreedyAgent",
    "ConservativeAgent",
    "run_baseline_evaluation",
]
