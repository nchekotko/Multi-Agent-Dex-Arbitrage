"""
Nash equilibrium analysis for multi-agent systems.

Analyzes convergence to Nash equilibrium and best response dynamics.
"""

from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
import numpy as np

from ..config import Config
from ..env.multi_agent_dex_env import MultiAgentDEXEnv


@dataclass
class BestResponseResult:
    """Result of best response analysis for one agent."""

    agent_id: str
    current_payoff: float
    best_response_payoff: float
    improvement_potential: float
    is_best_response: bool
    iterations_to_converge: int = 0


@dataclass
class EquilibriumCheckResult:
    """Result of Nash equilibrium check."""

    is_nash_equilibrium: bool
    epsilon: float  # How close to Nash (0 = exact Nash)
    agent_results: Dict[str, BestResponseResult] = field(default_factory=dict)
    max_improvement: float = 0.0
    convergence_metric: float = 0.0


class EquilibriumAnalyzer:
    """
    Analyze Nash equilibrium convergence and best response dynamics.

    Nash equilibrium: A state where no agent can improve by
    unilaterally changing their strategy.
    """

    def __init__(self, config: Optional[Config] = None):
        """
        Initialize analyzer.

        Args:
            config: Configuration
        """
        self.config = config or Config()
        self.convergence_history: List[float] = []
        self.payoff_history: Dict[str, List[float]] = {}

    def check_best_response(
        self,
        env: MultiAgentDEXEnv,
        policies: Dict[str, Any],
        agent_id: str,
        n_episodes: int = 20,
        n_alternative_actions: int = 10,
    ) -> BestResponseResult:
        """
        Check if agent's current policy is best response to others.

        Args:
            env: Environment
            policies: {agent_id: policy} dictionary
            agent_id: Agent to analyze
            n_episodes: Episodes for evaluation
            n_alternative_actions: Number of alternative actions to try

        Returns:
            BestResponseResult
        """
        # Evaluate current policy
        current_payoff = self._evaluate_policy(
            env, policies, agent_id, n_episodes
        )

        # Try alternative actions and find best
        best_alternative_payoff = current_payoff

        for _ in range(n_alternative_actions):
            # Create modified policy (random perturbation)
            modified_policies = policies.copy()
            # In a real implementation, this would modify the policy
            # For now, we simulate by adding noise to actions

            alt_payoff = self._evaluate_random_deviation(
                env, policies, agent_id, n_episodes
            )

            if alt_payoff > best_alternative_payoff:
                best_alternative_payoff = alt_payoff

        improvement = best_alternative_payoff - current_payoff
        is_best_response = improvement <= self.config.analysis.nash_convergence_threshold

        return BestResponseResult(
            agent_id=agent_id,
            current_payoff=current_payoff,
            best_response_payoff=best_alternative_payoff,
            improvement_potential=improvement,
            is_best_response=is_best_response,
        )

    def _evaluate_policy(
        self,
        env: MultiAgentDEXEnv,
        policies: Dict[str, Any],
        target_agent: str,
        n_episodes: int,
    ) -> float:
        """Evaluate policy payoff for target agent."""
        total_payoff = 0.0

        for _ in range(n_episodes):
            obs, _ = env.reset()
            done = {"__all__": False}
            episode_payoff = 0.0

            while not done["__all__"]:
                actions = {}
                for agent_id, agent_obs in obs.items():
                    if agent_id == "__all__":
                        continue

                    if agent_id in policies and policies[agent_id] is not None:
                        # Use policy to get action
                        action = self._get_policy_action(policies[agent_id], agent_obs)
                    else:
                        # Random action
                        action = env.action_space.sample()
                    actions[agent_id] = action

                obs, rewards, terminateds, _, infos = env.step(actions)
                done = terminateds

                episode_payoff += rewards.get(target_agent, 0.0)

            total_payoff += episode_payoff

        return total_payoff / n_episodes

    def _evaluate_random_deviation(
        self,
        env: MultiAgentDEXEnv,
        policies: Dict[str, Any],
        target_agent: str,
        n_episodes: int,
    ) -> float:
        """Evaluate payoff when target agent deviates randomly."""
        total_payoff = 0.0

        for _ in range(n_episodes):
            obs, _ = env.reset()
            done = {"__all__": False}
            episode_payoff = 0.0

            while not done["__all__"]:
                actions = {}
                for agent_id, agent_obs in obs.items():
                    if agent_id == "__all__":
                        continue

                    if agent_id == target_agent:
                        # Random deviation for target agent
                        action = env.action_space.sample()
                    elif agent_id in policies and policies[agent_id] is not None:
                        action = self._get_policy_action(policies[agent_id], agent_obs)
                    else:
                        action = env.action_space.sample()
                    actions[agent_id] = action

                obs, rewards, terminateds, _, _ = env.step(actions)
                done = terminateds

                episode_payoff += rewards.get(target_agent, 0.0)

            total_payoff += episode_payoff

        return total_payoff / n_episodes

    def _get_policy_action(self, policy: Any, obs: np.ndarray) -> np.ndarray:
        """Get action from policy."""
        if hasattr(policy, "compute_single_action"):
            return policy.compute_single_action(obs)
        elif callable(policy):
            return policy(obs)
        else:
            # Assume it's a simple action array
            return np.array(policy)

    def check_nash_equilibrium(
        self,
        env: MultiAgentDEXEnv,
        policies: Dict[str, Any],
        threshold: Optional[float] = None,
    ) -> EquilibriumCheckResult:
        """
        Check if system has converged to Nash equilibrium.

        Args:
            env: Environment
            policies: {agent_id: policy}
            threshold: Convergence threshold

        Returns:
            EquilibriumCheckResult
        """
        threshold = threshold or self.config.analysis.nash_convergence_threshold

        agent_results = {}
        is_nash = True
        max_improvement = 0.0

        for agent_id in env.get_agent_ids():
            result = self.check_best_response(env, policies, agent_id)
            agent_results[agent_id] = result

            if not result.is_best_response:
                is_nash = False

            max_improvement = max(max_improvement, result.improvement_potential)

        # Convergence metric: average improvement potential
        avg_improvement = np.mean([r.improvement_potential for r in agent_results.values()])

        return EquilibriumCheckResult(
            is_nash_equilibrium=is_nash,
            epsilon=max_improvement,
            agent_results=agent_results,
            max_improvement=max_improvement,
            convergence_metric=avg_improvement,
        )

    def track_convergence(
        self,
        payoffs: Dict[str, float],
    ) -> float:
        """
        Track convergence over training.

        Args:
            payoffs: Current payoffs for all agents

        Returns:
            Convergence metric (lower = more stable)
        """
        for agent_id, payoff in payoffs.items():
            if agent_id not in self.payoff_history:
                self.payoff_history[agent_id] = []
            self.payoff_history[agent_id].append(payoff)

        # Calculate stability (variance of recent payoffs)
        window = min(100, len(next(iter(self.payoff_history.values()))))
        if window < 10:
            return float("inf")

        variances = []
        for history in self.payoff_history.values():
            recent = history[-window:]
            variances.append(np.var(recent))

        convergence = np.mean(variances)
        self.convergence_history.append(convergence)

        return convergence

    def generate_utility_surface(
        self,
        env: MultiAgentDEXEnv,
        target_agent: str,
        other_policies: Dict[str, Any],
        action_dim_1: int = 0,
        action_dim_2: int = 1,
        resolution: int = 20,
        n_episodes: int = 5,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate utility surface for visualization.

        Varies two action dimensions while keeping others fixed.

        Args:
            env: Environment
            target_agent: Agent to analyze
            other_policies: Policies for other agents
            action_dim_1: First action dimension to vary
            action_dim_2: Second action dimension to vary
            resolution: Grid resolution
            n_episodes: Episodes per point

        Returns:
            Tuple of (x_grid, y_grid, utility_surface)
        """
        action_low = env.action_space.low
        action_high = env.action_space.high

        x = np.linspace(action_low[action_dim_1], action_high[action_dim_1], resolution)
        y = np.linspace(action_low[action_dim_2], action_high[action_dim_2], resolution)

        utility_surface = np.zeros((resolution, resolution))

        # Base action (middle of action space)
        base_action = (action_low + action_high) / 2

        for i, x_val in enumerate(x):
            for j, y_val in enumerate(y):
                # Create fixed action
                fixed_action = base_action.copy()
                fixed_action[action_dim_1] = x_val
                fixed_action[action_dim_2] = y_val

                # Evaluate
                total_utility = 0.0
                for _ in range(n_episodes):
                    obs, _ = env.reset()
                    done = {"__all__": False}
                    episode_utility = 0.0

                    while not done["__all__"]:
                        actions = {}
                        for agent_id in obs.keys():
                            if agent_id == "__all__":
                                continue
                            if agent_id == target_agent:
                                actions[agent_id] = fixed_action
                            elif agent_id in other_policies:
                                actions[agent_id] = self._get_policy_action(
                                    other_policies[agent_id], obs[agent_id]
                                )
                            else:
                                actions[agent_id] = env.action_space.sample()

                        obs, rewards, terminateds, _, _ = env.step(actions)
                        done = terminateds
                        episode_utility += rewards.get(target_agent, 0.0)

                    total_utility += episode_utility

                utility_surface[i, j] = total_utility / n_episodes

        return x, y, utility_surface

    def analyze_payoff_dynamics(
        self,
        n_recent: int = 100,
    ) -> Dict[str, Any]:
        """
        Analyze payoff dynamics over training.

        Args:
            n_recent: Number of recent points to analyze

        Returns:
            Analysis results
        """
        if not self.payoff_history:
            return {"error": "No payoff history available"}

        results = {}

        for agent_id, history in self.payoff_history.items():
            recent = history[-n_recent:] if len(history) >= n_recent else history

            results[agent_id] = {
                "mean_payoff": np.mean(recent),
                "std_payoff": np.std(recent),
                "trend": np.polyfit(range(len(recent)), recent, 1)[0] if len(recent) > 1 else 0,
                "is_stable": np.std(recent) < self.config.analysis.nash_convergence_threshold,
            }

        # Cross-agent analysis
        if len(self.payoff_history) > 1:
            payoff_arrays = [np.array(h[-n_recent:]) for h in self.payoff_history.values()]
            min_len = min(len(a) for a in payoff_arrays)
            payoff_arrays = [a[-min_len:] for a in payoff_arrays]

            if min_len > 1:
                results["correlation_matrix"] = np.corrcoef(payoff_arrays).tolist()
                results["payoff_inequality"] = np.std([np.mean(a) for a in payoff_arrays])

        return results

    def reset(self) -> None:
        """Reset analyzer state."""
        self.convergence_history = []
        self.payoff_history = {}
