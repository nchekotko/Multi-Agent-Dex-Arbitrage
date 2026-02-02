"""
Policy utilities for multi-agent RL.

Provides policy mapping functions and configurations for RLlib.
"""

from typing import Dict, Optional, Any, Callable
from gymnasium import spaces

from ..config import Config


def default_policy_mapping_fn(
    agent_id: str,
    episode: Any = None,
    worker: Any = None,
    **kwargs,
) -> str:
    """
    Default policy mapping: each agent gets its own policy.

    Args:
        agent_id: Agent identifier
        episode: Episode object (unused)
        worker: Worker object (unused)

    Returns:
        Policy ID (same as agent_id)
    """
    return agent_id


def shared_policy_mapping_fn(
    agent_id: str,
    episode: Any = None,
    worker: Any = None,
    **kwargs,
) -> str:
    """
    Shared policy mapping: all agents use the same policy.

    Args:
        agent_id: Agent identifier
        episode: Episode object (unused)
        worker: Worker object (unused)

    Returns:
        Shared policy ID
    """
    return "shared_policy"


def grouped_policy_mapping_fn(
    agent_id: str,
    episode: Any = None,
    worker: Any = None,
    n_groups: int = 2,
    **kwargs,
) -> str:
    """
    Grouped policy mapping: agents grouped by strategy type.

    Args:
        agent_id: Agent identifier (format: "agent_X")
        episode: Episode object (unused)
        worker: Worker object (unused)
        n_groups: Number of policy groups

    Returns:
        Group policy ID
    """
    try:
        agent_num = int(agent_id.split("_")[-1])
        group = agent_num % n_groups
        return f"group_policy_{group}"
    except (ValueError, IndexError):
        return "group_policy_0"


def get_policy_mapping_fn(
    policy_type: str,
    **kwargs,
) -> Callable:
    """
    Get policy mapping function by type.

    Args:
        policy_type: One of "per_agent", "shared", "grouped"

    Returns:
        Policy mapping function
    """
    if policy_type == "per_agent":
        return default_policy_mapping_fn
    elif policy_type == "shared":
        return shared_policy_mapping_fn
    elif policy_type == "grouped":
        return lambda *args, **kw: grouped_policy_mapping_fn(*args, **kwargs, **kw)
    else:
        return default_policy_mapping_fn


def create_policy_specs(
    config: Config,
    observation_space: spaces.Space,
    action_space: spaces.Space,
) -> Dict[str, Dict]:
    """
    Create policy specifications for RLlib.

    Args:
        config: Configuration
        observation_space: Environment observation space
        action_space: Environment action space

    Returns:
        Dict of policy specifications
    """
    n_agents = config.multi_agent.n_agents
    policy_type = config.rllib.policy_type

    policies = {}

    if policy_type == "per_agent":
        # Each agent gets its own policy
        for i in range(n_agents):
            agent_id = f"agent_{i}"
            policies[agent_id] = (
                None,  # Use default policy class
                observation_space,
                action_space,
                {},  # Additional config
            )

    elif policy_type == "shared":
        # Single shared policy
        policies["shared_policy"] = (
            None,
            observation_space,
            action_space,
            {},
        )

    elif policy_type == "grouped":
        # Grouped policies (default: 2 groups)
        n_groups = 2
        for g in range(n_groups):
            policies[f"group_policy_{g}"] = (
                None,
                observation_space,
                action_space,
                {},
            )

    return policies


def get_policies_to_train(
    config: Config,
) -> list:
    """
    Get list of policy IDs that should be trained.

    Args:
        config: Configuration

    Returns:
        List of policy IDs to train
    """
    n_agents = config.multi_agent.n_agents
    policy_type = config.rllib.policy_type

    if policy_type == "per_agent":
        return [f"agent_{i}" for i in range(n_agents)]
    elif policy_type == "shared":
        return ["shared_policy"]
    elif policy_type == "grouped":
        n_groups = 2
        return [f"group_policy_{g}" for g in range(n_groups)]
    else:
        return [f"agent_{i}" for i in range(n_agents)]


class PolicyConfig:
    """Configuration for a single policy."""

    def __init__(
        self,
        policy_id: str,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        model_config: Optional[Dict] = None,
    ):
        self.policy_id = policy_id
        self.observation_space = observation_space
        self.action_space = action_space
        self.model_config = model_config or self._default_model_config()

    def _default_model_config(self) -> Dict:
        """Default neural network configuration."""
        return {
            "fcnet_hiddens": [256, 256],
            "fcnet_activation": "relu",
            "vf_share_layers": False,
        }

    def to_spec(self) -> tuple:
        """Convert to RLlib policy spec format."""
        return (
            None,  # Policy class (None = default)
            self.observation_space,
            self.action_space,
            {"model": self.model_config},
        )


def calculate_policy_diversity(
    action_histories: Dict[str, list],
    n_bins: int = 20,
) -> float:
    """
    Calculate policy diversity using action distribution KL divergence.

    Args:
        action_histories: {policy_id: list of actions}
        n_bins: Number of histogram bins

    Returns:
        Average pairwise KL divergence (higher = more diverse)
    """
    import numpy as np
    from scipy import stats

    policy_ids = list(action_histories.keys())
    n_policies = len(policy_ids)

    if n_policies < 2:
        return 0.0

    # Flatten actions to single dimension for comparison
    def flatten_actions(actions):
        flat = []
        for a in actions:
            if hasattr(a, "__iter__"):
                flat.extend(a)
            else:
                flat.append(a)
        return np.array(flat)

    total_kl = 0.0
    count = 0

    for i in range(n_policies):
        for j in range(i + 1, n_policies):
            actions_i = flatten_actions(action_histories[policy_ids[i]])
            actions_j = flatten_actions(action_histories[policy_ids[j]])

            if len(actions_i) == 0 or len(actions_j) == 0:
                continue

            # Compute histograms
            min_val = min(actions_i.min(), actions_j.min())
            max_val = max(actions_i.max(), actions_j.max())

            if min_val == max_val:
                continue

            hist_i, _ = np.histogram(actions_i, bins=n_bins, range=(min_val, max_val), density=True)
            hist_j, _ = np.histogram(actions_j, bins=n_bins, range=(min_val, max_val), density=True)

            # Add small epsilon to avoid log(0)
            eps = 1e-10
            hist_i = hist_i + eps
            hist_j = hist_j + eps

            # Normalize
            hist_i = hist_i / hist_i.sum()
            hist_j = hist_j / hist_j.sum()

            # KL divergence (symmetric)
            kl_ij = stats.entropy(hist_i, hist_j)
            kl_ji = stats.entropy(hist_j, hist_i)
            kl = (kl_ij + kl_ji) / 2

            total_kl += kl
            count += 1

    return total_kl / count if count > 0 else 0.0
