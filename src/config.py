"""
Configuration module for Multi-Agent DEX Arbitrage system.

Uses dataclass-based configuration with YAML serialization support.
Follows the same patterns as market-maker-drl for consistency.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Literal
from pathlib import Path
import yaml


@dataclass
class PoolConfig:
    """Configuration for a single DEX liquidity pool."""

    name: str
    token_a: str
    token_b: str
    initial_reserve_a: float = 10_000.0
    initial_reserve_b: float = 20_000_000.0
    fee_percent: float = 0.3  # Uniswap standard 0.3%


@dataclass
class DEXConfig:
    """DEX simulator configuration."""

    pools: List[PoolConfig] = field(default_factory=lambda: [
        PoolConfig(
            name="ETH-USDC",
            token_a="ETH",
            token_b="USDC",
            initial_reserve_a=10_000.0,
            initial_reserve_b=20_000_000.0,
        ),
        PoolConfig(
            name="USDC-DAI",
            token_a="USDC",
            token_b="DAI",
            initial_reserve_a=10_000_000.0,
            initial_reserve_b=10_000_000.0,
        ),
        PoolConfig(
            name="ETH-DAI",
            token_a="ETH",
            token_b="DAI",
            initial_reserve_a=5_000.0,
            initial_reserve_b=10_000_000.0,
        ),
        PoolConfig(
            name="ETH-USDT",
            token_a="ETH",
            token_b="USDT",
            initial_reserve_a=3_000.0,
            initial_reserve_b=6_000_000.0,
        ),
    ])

    # Gas and transaction costs
    gas_cost_usd: float = 5.0
    max_slippage_percent: float = 1.0

    # Liquidity dynamics
    liquidity_update_prob: float = 0.01
    liquidity_change_range: tuple = (-0.05, 0.05)  # -5% to +5%

    # Price drift simulation
    price_drift_std: float = 0.001  # Per-step price volatility


@dataclass
class MultiAgentConfig:
    """Multi-agent environment configuration."""

    # Agent setup
    n_agents: int = 3
    max_agents: int = 5
    initial_cash_per_agent: float = 10_000.0

    # Episode parameters
    episode_length: int = 200

    # Observation space parameters
    n_arb_paths: int = 10
    price_history_window: int = 20

    # Action space parameters
    max_trade_size_usd: float = 1000.0
    min_trade_size_usd: float = 1.0

    # Reward shaping weights
    pnl_weight: float = 1.0
    inventory_penalty: float = 0.1
    execution_cost_weight: float = 0.5
    terminal_inventory_penalty: float = 0.01

    # Multi-agent dynamics
    action_execution_order: Literal["random", "priority", "simultaneous"] = "random"

    # Observation normalization
    price_normalization: float = 2000.0  # ETH price baseline
    liquidity_normalization: float = 10_000_000.0


@dataclass
class RLlibConfig:
    """RLlib training configuration."""

    # Algorithm selection
    algorithm: str = "PPO"

    # PPO hyperparameters
    learning_rate: float = 3e-4
    gamma: float = 0.99
    lambda_gae: float = 0.95
    clip_param: float = 0.2
    entropy_coeff: float = 0.01
    vf_loss_coeff: float = 0.5

    # Training batch settings
    train_batch_size: int = 4000
    sgd_minibatch_size: int = 128
    num_sgd_iter: int = 10

    # Multi-agent policy setup
    policy_type: Literal["per_agent", "shared", "grouped"] = "per_agent"

    # Training resources
    total_timesteps: int = 1_000_000
    num_workers: int = 4
    num_envs_per_worker: int = 1
    num_gpus: int = 0

    # Checkpointing
    checkpoint_freq: int = 50

    # Logging
    tensorboard_dir: str = "./results/logs/tensorboard"
    wandb_project: Optional[str] = None


@dataclass
class AnalysisConfig:
    """Analysis and game theory configuration."""

    # Nash equilibrium analysis
    nash_convergence_threshold: float = 0.01
    best_response_iterations: int = 100

    # Strategy diversity
    kl_divergence_bins: int = 20
    kl_divergence_window: int = 100

    # Profit distribution
    gini_coefficient_enabled: bool = True

    # MEV analysis
    mev_simulation_enabled: bool = True
    sandwich_attack_probability: float = 0.1

    # Robustness testing scenarios
    robustness_scenarios: List[str] = field(default_factory=lambda: [
        "liquidity_spike",
        "pool_collapse",
        "new_competitor",
        "network_congestion",
    ])

    # Evaluation
    eval_episodes: int = 50


@dataclass
class Config:
    """Main configuration container."""

    dex: DEXConfig = field(default_factory=DEXConfig)
    multi_agent: MultiAgentConfig = field(default_factory=MultiAgentConfig)
    rllib: RLlibConfig = field(default_factory=RLlibConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)

    # Global settings
    seed: int = 42
    project_name: str = "multi-agent-dex-arb"

    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        """Load configuration from YAML file."""
        with open(path, "r") as f:
            data = yaml.safe_load(f)

        # Reconstruct nested dataclasses
        config = cls()

        if "dex" in data:
            dex_data = data["dex"]
            if "pools" in dex_data:
                dex_data["pools"] = [PoolConfig(**p) for p in dex_data["pools"]]
            config.dex = DEXConfig(**dex_data)

        if "multi_agent" in data:
            config.multi_agent = MultiAgentConfig(**data["multi_agent"])

        if "rllib" in data:
            config.rllib = RLlibConfig(**data["rllib"])

        if "analysis" in data:
            config.analysis = AnalysisConfig(**data["analysis"])

        if "seed" in data:
            config.seed = data["seed"]

        if "project_name" in data:
            config.project_name = data["project_name"]

        return config

    def to_yaml(self, path: str) -> None:
        """Save configuration to YAML file."""
        data = {
            "seed": self.seed,
            "project_name": self.project_name,
            "dex": {
                "pools": [
                    {
                        "name": p.name,
                        "token_a": p.token_a,
                        "token_b": p.token_b,
                        "initial_reserve_a": p.initial_reserve_a,
                        "initial_reserve_b": p.initial_reserve_b,
                        "fee_percent": p.fee_percent,
                    }
                    for p in self.dex.pools
                ],
                "gas_cost_usd": self.dex.gas_cost_usd,
                "max_slippage_percent": self.dex.max_slippage_percent,
                "liquidity_update_prob": self.dex.liquidity_update_prob,
                "liquidity_change_range": list(self.dex.liquidity_change_range),
                "price_drift_std": self.dex.price_drift_std,
            },
            "multi_agent": {
                "n_agents": self.multi_agent.n_agents,
                "max_agents": self.multi_agent.max_agents,
                "initial_cash_per_agent": self.multi_agent.initial_cash_per_agent,
                "episode_length": self.multi_agent.episode_length,
                "n_arb_paths": self.multi_agent.n_arb_paths,
                "price_history_window": self.multi_agent.price_history_window,
                "max_trade_size_usd": self.multi_agent.max_trade_size_usd,
                "min_trade_size_usd": self.multi_agent.min_trade_size_usd,
                "pnl_weight": self.multi_agent.pnl_weight,
                "inventory_penalty": self.multi_agent.inventory_penalty,
                "execution_cost_weight": self.multi_agent.execution_cost_weight,
                "terminal_inventory_penalty": self.multi_agent.terminal_inventory_penalty,
                "action_execution_order": self.multi_agent.action_execution_order,
                "price_normalization": self.multi_agent.price_normalization,
                "liquidity_normalization": self.multi_agent.liquidity_normalization,
            },
            "rllib": {
                "algorithm": self.rllib.algorithm,
                "learning_rate": self.rllib.learning_rate,
                "gamma": self.rllib.gamma,
                "lambda_gae": self.rllib.lambda_gae,
                "clip_param": self.rllib.clip_param,
                "entropy_coeff": self.rllib.entropy_coeff,
                "vf_loss_coeff": self.rllib.vf_loss_coeff,
                "train_batch_size": self.rllib.train_batch_size,
                "sgd_minibatch_size": self.rllib.sgd_minibatch_size,
                "num_sgd_iter": self.rllib.num_sgd_iter,
                "policy_type": self.rllib.policy_type,
                "total_timesteps": self.rllib.total_timesteps,
                "num_workers": self.rllib.num_workers,
                "num_envs_per_worker": self.rllib.num_envs_per_worker,
                "num_gpus": self.rllib.num_gpus,
                "checkpoint_freq": self.rllib.checkpoint_freq,
                "tensorboard_dir": self.rllib.tensorboard_dir,
                "wandb_project": self.rllib.wandb_project,
            },
            "analysis": {
                "nash_convergence_threshold": self.analysis.nash_convergence_threshold,
                "best_response_iterations": self.analysis.best_response_iterations,
                "kl_divergence_bins": self.analysis.kl_divergence_bins,
                "kl_divergence_window": self.analysis.kl_divergence_window,
                "gini_coefficient_enabled": self.analysis.gini_coefficient_enabled,
                "mev_simulation_enabled": self.analysis.mev_simulation_enabled,
                "sandwich_attack_probability": self.analysis.sandwich_attack_probability,
                "robustness_scenarios": self.analysis.robustness_scenarios,
                "eval_episodes": self.analysis.eval_episodes,
            },
        }

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)

    def get_tokens(self) -> List[str]:
        """Get list of all unique tokens across pools."""
        tokens = set()
        for pool in self.dex.pools:
            tokens.add(pool.token_a)
            tokens.add(pool.token_b)
        return sorted(list(tokens))

    def get_pool_names(self) -> List[str]:
        """Get list of all pool names."""
        return [pool.name for pool in self.dex.pools]


# Default configuration instance
DEFAULT_CONFIG = Config()
