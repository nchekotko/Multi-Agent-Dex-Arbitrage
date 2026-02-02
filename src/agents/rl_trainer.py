"""
RLlib-based trainer for multi-agent DEX arbitrage.

Supports PPO with multi-agent configuration.
"""

from typing import Dict, Optional, Any, List
from pathlib import Path
import numpy as np

try:
    import ray
    from ray import tune
    from ray.rllib.algorithms.ppo import PPOConfig
    from ray.rllib.algorithms.callbacks import DefaultCallbacks
    from ray.rllib.env import BaseEnv
    from ray.rllib.evaluation import Episode
    from ray.rllib.policy import Policy
    from ray.rllib.utils.typing import PolicyID

    RLLIB_AVAILABLE = True
except ImportError:
    RLLIB_AVAILABLE = False
    ray = None
    tune = None
    PPOConfig = None
    DefaultCallbacks = object

from ..env.multi_agent_dex_env import MultiAgentDEXEnv
from ..config import Config
from .policy_utils import (
    get_policy_mapping_fn,
    create_policy_specs,
    get_policies_to_train,
)


class DEXMetricsCallback(DefaultCallbacks if RLLIB_AVAILABLE else object):
    """Custom callback for logging DEX-specific metrics."""

    def on_episode_end(
        self,
        *,
        worker: Any,
        base_env: Any,
        policies: Dict[str, Any],
        episode: Any,
        env_index: int,
        **kwargs,
    ) -> None:
        """Log custom metrics at episode end."""
        # Get environment
        env = base_env.get_sub_environments()[env_index]

        if hasattr(env, "get_episode_statistics"):
            stats = env.get_episode_statistics()

            # Log aggregate metrics
            episode.custom_metrics["total_pnl"] = stats.get("total_pnl", 0)
            episode.custom_metrics["mean_pnl"] = stats.get("mean_pnl", 0)
            episode.custom_metrics["portfolio_gini"] = stats.get("portfolio_gini", 0)

            # Log per-agent metrics
            agent_stats = stats.get("agent_stats", {})
            for agent_id, agent_stat in agent_stats.items():
                episode.custom_metrics[f"{agent_id}_pnl"] = agent_stat.get("final_pnl", 0)
                episode.custom_metrics[f"{agent_id}_trades"] = agent_stat.get("total_trades", 0)


class MultiAgentDEXTrainer:
    """
    RLlib-based trainer for multi-agent DEX arbitrage.

    Features:
    - Multi-agent PPO training
    - Configurable policy mapping (per-agent, shared, grouped)
    - Custom metrics logging
    - Checkpoint management
    """

    def __init__(
        self,
        config: Optional[Config] = None,
        experiment_name: str = "dex_arb_multi_agent",
    ):
        """
        Initialize trainer.

        Args:
            config: Configuration object
            experiment_name: Name for logging and checkpoints
        """
        if not RLLIB_AVAILABLE:
            raise ImportError(
                "RLlib is not available. Install with: pip install 'ray[rllib]'"
            )

        self.config = config or Config()
        self.experiment_name = experiment_name

        # Paths
        self.log_dir = Path(self.config.rllib.tensorboard_dir) / experiment_name
        self.model_dir = Path("./results/trained_models") / experiment_name
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)

        # Initialize Ray if needed
        if not ray.is_initialized():
            ray.init(ignore_reinit_error=True, logging_level="WARNING")

        self.algo = None
        self._training_results: List[Dict] = []

    def _create_algo_config(self) -> "PPOConfig":
        """Create RLlib algorithm configuration."""
        # Register environment
        env_name = f"MultiAgentDEX-{self.experiment_name}"

        def env_creator(env_config):
            cfg = env_config.get("config", self.config)
            return MultiAgentDEXEnv(config=cfg)

        tune.register_env(env_name, env_creator)

        # Create a temporary env to get spaces
        temp_env = MultiAgentDEXEnv(config=self.config)
        obs_space = temp_env.observation_space
        action_space = temp_env.action_space
        temp_env.close()

        # Create policies
        policies = create_policy_specs(self.config, obs_space, action_space)
        policy_mapping_fn = get_policy_mapping_fn(self.config.rllib.policy_type)
        policies_to_train = get_policies_to_train(self.config)

        # Build PPO config
        algo_config = (
            PPOConfig()
            .environment(
                env=env_name,
                env_config={"config": self.config},
            )
            .framework("torch")
            .rollouts(
                num_rollout_workers=self.config.rllib.num_workers,
                num_envs_per_worker=self.config.rllib.num_envs_per_worker,
                rollout_fragment_length="auto",
            )
            .training(
                lr=self.config.rllib.learning_rate,
                gamma=self.config.rllib.gamma,
                lambda_=self.config.rllib.lambda_gae,
                train_batch_size=self.config.rllib.train_batch_size,
                sgd_minibatch_size=self.config.rllib.sgd_minibatch_size,
                num_sgd_iter=self.config.rllib.num_sgd_iter,
                clip_param=self.config.rllib.clip_param,
                entropy_coeff=self.config.rllib.entropy_coeff,
                vf_loss_coeff=self.config.rllib.vf_loss_coeff,
            )
            .multi_agent(
                policies=policies,
                policy_mapping_fn=policy_mapping_fn,
                policies_to_train=policies_to_train,
            )
            .resources(
                num_gpus=self.config.rllib.num_gpus,
            )
            .callbacks(DEXMetricsCallback)
            .debugging(
                seed=self.config.seed,
            )
        )

        return algo_config

    def train(
        self,
        total_timesteps: Optional[int] = None,
        checkpoint_freq: Optional[int] = None,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """
        Train multi-agent system.

        Args:
            total_timesteps: Total training timesteps (overrides config)
            checkpoint_freq: Checkpoint frequency (overrides config)
            verbose: Print progress

        Returns:
            Training results dictionary
        """
        timesteps = total_timesteps or self.config.rllib.total_timesteps
        ckpt_freq = checkpoint_freq or self.config.rllib.checkpoint_freq

        if verbose:
            print(f"\n{'='*60}")
            print(f"Starting Multi-Agent Training: {self.experiment_name}")
            print(f"{'='*60}")
            print(f"Agents: {self.config.multi_agent.n_agents}")
            print(f"Policy type: {self.config.rllib.policy_type}")
            print(f"Total timesteps: {timesteps:,}")
            print(f"Workers: {self.config.rllib.num_workers}")
            print(f"{'='*60}\n")

        # Build algorithm
        algo_config = self._create_algo_config()
        self.algo = algo_config.build()

        # Training loop
        self._training_results = []
        timesteps_done = 0
        iteration = 0

        while timesteps_done < timesteps:
            result = self.algo.train()
            self._training_results.append(result)

            timesteps_done = result.get("timesteps_total", 0)
            iteration += 1

            # Log progress
            if verbose and iteration % 10 == 0:
                self._log_progress(result, timesteps_done, timesteps)

            # Checkpoint
            if iteration % ckpt_freq == 0:
                ckpt_path = str(self.model_dir / f"checkpoint_{iteration:06d}")
                self.save(ckpt_path)

        # Final save
        final_path = str(self.model_dir / "final")
        self.save(final_path)

        if verbose:
            print(f"\n{'='*60}")
            print("Training completed!")
            print(f"Final model saved to: {final_path}")
            print(f"{'='*60}\n")

        return {
            "final_result": self._training_results[-1] if self._training_results else {},
            "all_results": self._training_results,
            "total_iterations": iteration,
            "total_timesteps": timesteps_done,
        }

    def _log_progress(
        self,
        result: Dict,
        done: int,
        total: int,
    ) -> None:
        """Log training progress."""
        progress = (done / total) * 100

        episode_reward_mean = result.get("episode_reward_mean", 0)
        policy_reward_mean = result.get("policy_reward_mean", {})

        print(f"Progress: {progress:.1f}% ({done:,}/{total:,} timesteps)")
        print(f"  Episode reward mean: {episode_reward_mean:.4f}")

        for policy_id, reward in policy_reward_mean.items():
            print(f"  {policy_id}: {reward:.4f}")

        # Custom metrics
        custom = result.get("custom_metrics", {})
        if "total_pnl_mean" in custom:
            print(f"  Total PnL: ${custom['total_pnl_mean']:.2f}")
        if "portfolio_gini_mean" in custom:
            print(f"  Gini: {custom['portfolio_gini_mean']:.4f}")

        print()

    def save(self, path: str) -> str:
        """
        Save trained model.

        Args:
            path: Save path

        Returns:
            Actual checkpoint path
        """
        if self.algo is None:
            raise ValueError("No algorithm to save. Train first!")

        checkpoint = self.algo.save(path)
        print(f"Checkpoint saved: {checkpoint}")
        return checkpoint

    def load(self, path: str) -> None:
        """
        Load trained model.

        Args:
            path: Checkpoint path
        """
        if self.algo is None:
            algo_config = self._create_algo_config()
            self.algo = algo_config.build()

        self.algo.restore(path)
        print(f"Model loaded from: {path}")

    def evaluate(
        self,
        n_episodes: int = 10,
        deterministic: bool = True,
    ) -> Dict[str, Any]:
        """
        Evaluate trained policies.

        Args:
            n_episodes: Number of evaluation episodes
            deterministic: Use deterministic actions

        Returns:
            Evaluation results
        """
        if self.algo is None:
            raise ValueError("No algorithm to evaluate. Train or load first!")

        env = MultiAgentDEXEnv(config=self.config)

        results = {
            agent_id: {
                "rewards": [],
                "pnls": [],
                "trades": [],
            }
            for agent_id in env.get_agent_ids()
        }

        episode_stats = []

        for ep in range(n_episodes):
            obs, info = env.reset()
            done = {"__all__": False}
            episode_rewards = {aid: 0.0 for aid in env.get_agent_ids()}

            while not done["__all__"]:
                actions = {}
                for agent_id, agent_obs in obs.items():
                    if agent_id == "__all__":
                        continue

                    policy_id = get_policy_mapping_fn(
                        self.config.rllib.policy_type
                    )(agent_id, None, None)

                    action = self.algo.compute_single_action(
                        agent_obs,
                        policy_id=policy_id,
                        explore=not deterministic,
                    )
                    actions[agent_id] = action

                obs, rewards, terminateds, truncateds, infos = env.step(actions)
                done = terminateds

                for agent_id, reward in rewards.items():
                    if agent_id != "__all__":
                        episode_rewards[agent_id] += reward

            # Collect episode statistics
            stats = env.get_episode_statistics()
            episode_stats.append(stats)

            for agent_id in env.get_agent_ids():
                results[agent_id]["rewards"].append(episode_rewards[agent_id])
                results[agent_id]["pnls"].append(
                    stats["agent_stats"][agent_id]["final_pnl"]
                )
                results[agent_id]["trades"].append(
                    stats["agent_stats"][agent_id]["total_trades"]
                )

        env.close()

        # Aggregate results
        summary = {
            "n_episodes": n_episodes,
            "agent_results": {},
        }

        for agent_id, data in results.items():
            summary["agent_results"][agent_id] = {
                "mean_reward": np.mean(data["rewards"]),
                "std_reward": np.std(data["rewards"]),
                "mean_pnl": np.mean(data["pnls"]),
                "std_pnl": np.std(data["pnls"]),
                "mean_trades": np.mean(data["trades"]),
                "win_rate": np.mean([p > 0 for p in data["pnls"]]),
            }

        # Overall metrics
        all_pnls = [p for d in results.values() for p in d["pnls"]]
        summary["overall"] = {
            "total_mean_pnl": np.mean(all_pnls),
            "total_std_pnl": np.std(all_pnls),
            "mean_gini": np.mean([s.get("portfolio_gini", 0) for s in episode_stats]),
        }

        return summary

    def get_training_curves(self) -> Dict[str, List[float]]:
        """Get training curves from results."""
        if not self._training_results:
            return {}

        curves = {
            "episode_reward_mean": [],
            "episode_reward_min": [],
            "episode_reward_max": [],
            "timesteps_total": [],
        }

        for result in self._training_results:
            curves["episode_reward_mean"].append(
                result.get("episode_reward_mean", 0)
            )
            curves["episode_reward_min"].append(
                result.get("episode_reward_min", 0)
            )
            curves["episode_reward_max"].append(
                result.get("episode_reward_max", 0)
            )
            curves["timesteps_total"].append(
                result.get("timesteps_total", 0)
            )

        return curves

    def close(self) -> None:
        """Clean up resources."""
        if self.algo is not None:
            self.algo.stop()
            self.algo = None

        # Don't shutdown Ray here as it might be used elsewhere


def quick_train(
    n_agents: int = 3,
    timesteps: int = 100_000,
    seed: int = 42,
) -> MultiAgentDEXTrainer:
    """
    Quick training helper function.

    Args:
        n_agents: Number of agents
        timesteps: Training timesteps
        seed: Random seed

    Returns:
        Trained MultiAgentDEXTrainer
    """
    config = Config()
    config.multi_agent.n_agents = n_agents
    config.rllib.total_timesteps = timesteps
    config.seed = seed

    trainer = MultiAgentDEXTrainer(
        config=config,
        experiment_name=f"quick_train_{n_agents}agents",
    )

    trainer.train(verbose=True)
    return trainer
