"""
Independent agent wrapper for single-agent training and comparison.

Wraps the multi-agent environment for single-agent baseline experiments.
"""

from typing import Dict, Optional, Tuple, Any
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from ..env.multi_agent_dex_env import MultiAgentDEXEnv, OBSERVATION_DIM
from ..config import Config


class SingleAgentDEXEnv(gym.Env):
    """
    Single-agent wrapper for the multi-agent DEX environment.

    Used for:
    - Baseline single-agent training
    - Comparison with multi-agent performance
    - Simpler debugging and testing

    The wrapper extracts a single agent's view while other agents
    either do nothing or follow a simple heuristic.
    """

    metadata = {"render_modes": ["human", "ansi"]}

    def __init__(
        self,
        config: Optional[Config] = None,
        agent_id: str = "agent_0",
        other_agents_policy: str = "noop",
        render_mode: Optional[str] = None,
    ):
        """
        Initialize single-agent wrapper.

        Args:
            config: Configuration
            agent_id: ID of the agent to control
            other_agents_policy: Policy for other agents ("noop", "random", "greedy")
            render_mode: Render mode
        """
        super().__init__()

        # Ensure single agent config
        self.config = config or Config()
        self.agent_id = agent_id
        self.other_agents_policy = other_agents_policy
        self.render_mode = render_mode

        # Create multi-agent environment
        self.multi_env = MultiAgentDEXEnv(config=self.config, render_mode=render_mode)

        # Single agent spaces
        self.observation_space = self.multi_env.observation_space
        self.action_space = self.multi_env.action_space

        # Other agent IDs
        self.other_agent_ids = [
            aid for aid in self.multi_env.get_agent_ids()
            if aid != self.agent_id
        ]

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict] = None,
    ) -> Tuple[np.ndarray, Dict]:
        """
        Reset environment.

        Returns:
            Tuple of (observation, info) for controlled agent
        """
        obs_dict, info_dict = self.multi_env.reset(seed=seed, options=options)

        return obs_dict[self.agent_id], info_dict.get(self.agent_id, {})

    def step(
        self,
        action: np.ndarray,
    ) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute step.

        Args:
            action: Action for controlled agent

        Returns:
            Tuple of (observation, reward, terminated, truncated, info)
        """
        # Build action dict with other agents' actions
        action_dict = {self.agent_id: action}

        for other_id in self.other_agent_ids:
            other_action = self._get_other_agent_action(other_id)
            action_dict[other_id] = other_action

        # Step environment
        obs_dict, reward_dict, term_dict, trunc_dict, info_dict = self.multi_env.step(
            action_dict
        )

        return (
            obs_dict[self.agent_id],
            reward_dict.get(self.agent_id, 0.0),
            term_dict.get(self.agent_id, False),
            trunc_dict.get(self.agent_id, False),
            info_dict.get(self.agent_id, {}),
        )

    def _get_other_agent_action(self, agent_id: str) -> np.ndarray:
        """
        Get action for non-controlled agent.

        Args:
            agent_id: Agent ID

        Returns:
            Action array
        """
        if self.other_agents_policy == "noop":
            # Do nothing (path_idx=0, size=0, urgency=0)
            return np.array([0.0, 0.0, 0.0], dtype=np.float32)

        elif self.other_agents_policy == "random":
            # Random action
            return self.action_space.sample()

        elif self.other_agents_policy == "greedy":
            # Always try the best path with max size
            return np.array([
                0.0,  # Best path (index 0)
                self.config.multi_agent.max_trade_size_usd,
                0.5,  # Medium urgency
            ], dtype=np.float32)

        else:
            return np.array([0.0, 0.0, 0.0], dtype=np.float32)

    def render(self) -> Optional[str]:
        """Render environment."""
        return self.multi_env.render()

    def close(self) -> None:
        """Close environment."""
        self.multi_env.close()

    def get_episode_statistics(self) -> Dict[str, Any]:
        """Get episode statistics from underlying environment."""
        return self.multi_env.get_episode_statistics()


class RandomAgent:
    """Random baseline agent."""

    def __init__(self, action_space: spaces.Box):
        self.action_space = action_space

    def get_action(self, observation: np.ndarray) -> np.ndarray:
        """Get random action."""
        return self.action_space.sample()

    def reset(self) -> None:
        """Reset agent state."""
        pass


class GreedyAgent:
    """
    Greedy baseline agent.

    Always takes the best available opportunity with maximum size.
    """

    def __init__(
        self,
        action_space: spaces.Box,
        config: Optional[Config] = None,
    ):
        self.action_space = action_space
        self.config = config or Config()

    def get_action(self, observation: np.ndarray) -> np.ndarray:
        """
        Get greedy action.

        Takes the highest-profit opportunity available.
        """
        # Extract profit estimates from observation (indices 16-26)
        profits = observation[16:26]

        # Find best path
        best_path_idx = np.argmax(profits)
        best_profit = profits[best_path_idx]

        if best_profit > 0:
            # Take the opportunity
            return np.array([
                float(best_path_idx),
                self.config.multi_agent.max_trade_size_usd * 0.8,  # Use 80% of max
                0.5,  # Medium urgency
            ], dtype=np.float32)
        else:
            # No profitable opportunity - do nothing
            return np.array([0.0, 0.0, 0.0], dtype=np.float32)

    def reset(self) -> None:
        """Reset agent state."""
        pass


class ConservativeAgent:
    """
    Conservative baseline agent.

    Only takes opportunities with high confidence and small position sizes.
    """

    def __init__(
        self,
        action_space: spaces.Box,
        config: Optional[Config] = None,
        min_profit_threshold: float = 0.01,
        position_size_ratio: float = 0.2,
    ):
        self.action_space = action_space
        self.config = config or Config()
        self.min_profit_threshold = min_profit_threshold
        self.position_size_ratio = position_size_ratio

    def get_action(self, observation: np.ndarray) -> np.ndarray:
        """Get conservative action."""
        profits = observation[16:26]
        cash = observation[30] * self.config.multi_agent.initial_cash_per_agent

        # Find profitable paths above threshold
        profitable_mask = profits > self.min_profit_threshold
        if not profitable_mask.any():
            return np.array([0.0, 0.0, 0.0], dtype=np.float32)

        # Take best profitable opportunity with small size
        best_idx = np.argmax(profits * profitable_mask)
        trade_size = min(
            cash * self.position_size_ratio,
            self.config.multi_agent.max_trade_size_usd * 0.3,
        )

        return np.array([
            float(best_idx),
            trade_size,
            0.3,  # Low urgency (careful execution)
        ], dtype=np.float32)

    def reset(self) -> None:
        """Reset agent state."""
        pass


def run_baseline_evaluation(
    config: Optional[Config] = None,
    n_episodes: int = 50,
    agent_type: str = "random",
) -> Dict[str, Any]:
    """
    Run baseline evaluation.

    Args:
        config: Configuration
        n_episodes: Number of episodes
        agent_type: Type of baseline ("random", "greedy", "conservative")

    Returns:
        Evaluation results
    """
    config = config or Config()
    env = SingleAgentDEXEnv(config=config, other_agents_policy="random")

    # Create agent
    if agent_type == "random":
        agent = RandomAgent(env.action_space)
    elif agent_type == "greedy":
        agent = GreedyAgent(env.action_space, config)
    elif agent_type == "conservative":
        agent = ConservativeAgent(env.action_space, config)
    else:
        raise ValueError(f"Unknown agent type: {agent_type}")

    # Run episodes
    rewards = []
    pnls = []

    for ep in range(n_episodes):
        obs, info = env.reset()
        agent.reset()

        episode_reward = 0.0
        done = False

        while not done:
            action = agent.get_action(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            done = terminated or truncated

        rewards.append(episode_reward)

        # Get final PnL
        stats = env.get_episode_statistics()
        agent_pnl = stats["agent_stats"]["agent_0"]["final_pnl"]
        pnls.append(agent_pnl)

    env.close()

    return {
        "agent_type": agent_type,
        "n_episodes": n_episodes,
        "mean_reward": np.mean(rewards),
        "std_reward": np.std(rewards),
        "mean_pnl": np.mean(pnls),
        "std_pnl": np.std(pnls),
        "win_rate": np.mean([p > 0 for p in pnls]),
        "max_pnl": np.max(pnls),
        "min_pnl": np.min(pnls),
    }
