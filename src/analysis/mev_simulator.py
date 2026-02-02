"""
MEV (Maximal Extractable Value) simulation.

Simulates MEV extraction strategies like sandwich attacks
to test agent robustness.
"""

from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum
import numpy as np

from ..dex.simulator import DEXSimulator
from ..dex.cfmm import CFMM
from ..config import Config


class MEVStrategy(Enum):
    """Types of MEV extraction strategies."""

    SANDWICH = "sandwich"
    FRONT_RUN = "front_run"
    BACK_RUN = "back_run"
    ARBITRAGE = "arbitrage"


@dataclass
class MEVOpportunity:
    """Represents an MEV extraction opportunity."""

    strategy: MEVStrategy
    target_agent: str
    target_action: Dict[str, Any]
    estimated_profit: float
    required_capital: float
    risk_score: float  # 0-1, higher = riskier


@dataclass
class MEVExecutionResult:
    """Result of MEV extraction attempt."""

    success: bool
    strategy: MEVStrategy
    profit: float
    victim_loss: float
    gas_cost: float
    net_profit: float
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SandwichAttack:
    """Parameters for a sandwich attack."""

    front_run_amount: float
    back_run_amount: float
    target_pool: str
    target_token_in: str
    expected_profit: float


class MEVSimulator:
    """
    Simulate MEV extraction in DEX environment.

    MEV Strategies:
    1. Sandwich: Front-run + back-run a large trade
    2. Front-run: Execute before a profitable trade
    3. Back-run: Execute after a price-moving trade
    4. Arbitrage: Cross-pool arbitrage after price impact
    """

    def __init__(
        self,
        dex_simulator: DEXSimulator,
        config: Optional[Config] = None,
    ):
        """
        Initialize MEV simulator.

        Args:
            dex_simulator: DEX simulator instance
            config: Configuration
        """
        self.dex = dex_simulator
        self.config = config or Config()

        # MEV agent parameters
        self.mev_capital = 100_000.0  # MEV searcher capital
        self.gas_multiplier = 2.0  # MEV pays higher gas

        # Statistics
        self.total_extracted = 0.0
        self.total_victim_losses = 0.0
        self.attack_history: List[MEVExecutionResult] = []

    def detect_sandwich_opportunity(
        self,
        pending_action: Dict[str, Any],
        agent_id: str,
    ) -> Optional[SandwichAttack]:
        """
        Detect if a pending action can be sandwiched.

        Args:
            pending_action: The victim's pending action
            agent_id: Victim agent ID

        Returns:
            SandwichAttack if profitable, None otherwise
        """
        # Extract action details
        path_idx = pending_action.get("path_idx", 0)
        size_usd = pending_action.get("size_usd", 0)

        if size_usd < 100:  # Too small to sandwich profitably
            return None

        # For simplicity, assume action uses first pool in path
        # In reality, we'd need to trace the actual path

        # Find a pool to sandwich
        pool_names = list(self.dex.pools.keys())
        if not pool_names:
            return None

        target_pool_name = pool_names[0]  # Simplified
        target_pool = self.dex.pools[target_pool_name]

        # Calculate sandwich parameters
        # Front-run: buy before victim (push price up)
        # Victim: buys at higher price
        # Back-run: sell after victim (at elevated price)

        # Optimal front-run size (simplified formula)
        front_run_amount = min(
            size_usd * 0.5,  # Up to 50% of victim size
            self.mev_capital * 0.1,  # Max 10% of capital
        )

        # Estimate profit
        # Front-run moves price by X%
        # Victim moves price further
        # Back-run captures the difference

        liquidity = target_pool.reserve_a * target_pool.reserve_b
        price_impact_front = front_run_amount / (2 * np.sqrt(liquidity))
        price_impact_victim = size_usd / (2 * np.sqrt(liquidity))

        # Simplified profit estimation
        expected_profit = (
            front_run_amount * price_impact_victim * 0.5
            - self.dex.config.gas_cost_usd * 2 * self.gas_multiplier
        )

        if expected_profit <= 0:
            return None

        return SandwichAttack(
            front_run_amount=front_run_amount,
            back_run_amount=front_run_amount,  # Sell what we bought
            target_pool=target_pool_name,
            target_token_in=target_pool.token_b,  # Assume buying token_a
            expected_profit=expected_profit,
        )

    def execute_sandwich(
        self,
        attack: SandwichAttack,
        victim_action: Dict[str, Any],
    ) -> MEVExecutionResult:
        """
        Execute a sandwich attack.

        Args:
            attack: Sandwich attack parameters
            victim_action: Victim's action

        Returns:
            Execution result
        """
        pool = self.dex.pools.get(attack.target_pool)
        if pool is None:
            return MEVExecutionResult(
                success=False,
                strategy=MEVStrategy.SANDWICH,
                profit=0,
                victim_loss=0,
                gas_cost=0,
                net_profit=0,
                details={"error": "pool_not_found"},
            )

        # Record initial state
        initial_price = pool.price_a_in_b

        # 1. Front-run: Buy token_a with token_b
        front_result = pool.swap(attack.front_run_amount, attack.target_token_in)
        tokens_acquired = front_result.amount_out

        price_after_front = pool.price_a_in_b

        # 2. Victim executes (simulated by the environment)
        # We just record the price impact
        victim_size = victim_action.get("size_usd", 0)
        victim_result = pool.swap(victim_size * 0.1, attack.target_token_in)  # Simplified

        price_after_victim = pool.price_a_in_b

        # 3. Back-run: Sell tokens back
        # Swap token_a for token_b
        other_token = pool.token_a if attack.target_token_in == pool.token_b else pool.token_b
        back_result = pool.swap(tokens_acquired * 0.99, other_token)  # 99% to account for rounding

        tokens_received = back_result.amount_out

        # Calculate profit
        gross_profit = tokens_received - attack.front_run_amount
        gas_cost = self.dex.config.gas_cost_usd * 2 * self.gas_multiplier
        net_profit = gross_profit - gas_cost

        # Estimate victim loss (they paid higher price)
        victim_loss = victim_size * (price_after_front - initial_price) / initial_price

        # Update statistics
        if net_profit > 0:
            self.total_extracted += net_profit
            self.total_victim_losses += victim_loss

        result = MEVExecutionResult(
            success=net_profit > 0,
            strategy=MEVStrategy.SANDWICH,
            profit=gross_profit,
            victim_loss=victim_loss,
            gas_cost=gas_cost,
            net_profit=net_profit,
            details={
                "front_run_amount": attack.front_run_amount,
                "tokens_acquired": tokens_acquired,
                "tokens_received": tokens_received,
                "price_impact": (price_after_victim - initial_price) / initial_price,
            },
        )

        self.attack_history.append(result)
        return result

    def detect_front_run_opportunity(
        self,
        pending_action: Dict[str, Any],
    ) -> Optional[MEVOpportunity]:
        """
        Detect front-running opportunity.

        Args:
            pending_action: Pending action to potentially front-run

        Returns:
            MEVOpportunity if profitable
        """
        size_usd = pending_action.get("size_usd", 0)
        path_idx = pending_action.get("path_idx", 0)

        if size_usd < 500:  # Not worth front-running small trades
            return None

        # Estimate profit from front-running
        # (getting better price by executing first)
        estimated_profit = size_usd * 0.001  # ~0.1% of trade size
        gas_cost = self.dex.config.gas_cost_usd * self.gas_multiplier

        if estimated_profit <= gas_cost:
            return None

        return MEVOpportunity(
            strategy=MEVStrategy.FRONT_RUN,
            target_agent="victim",
            target_action=pending_action,
            estimated_profit=estimated_profit - gas_cost,
            required_capital=size_usd,
            risk_score=0.3,
        )

    def simulate_mev_impact(
        self,
        actions: Dict[str, Dict[str, Any]],
        attack_probability: Optional[float] = None,
    ) -> Tuple[Dict[str, float], List[MEVExecutionResult]]:
        """
        Simulate MEV impact on a set of agent actions.

        Args:
            actions: {agent_id: action_dict}
            attack_probability: Probability of MEV attack (default from config)

        Returns:
            Tuple of (adjusted_rewards, mev_results)
        """
        prob = attack_probability or self.config.analysis.sandwich_attack_probability

        adjusted_rewards = {}
        mev_results = []

        for agent_id, action in actions.items():
            # Check if this action gets MEV'd
            if np.random.random() < prob:
                # Detect opportunity
                sandwich = self.detect_sandwich_opportunity(action, agent_id)

                if sandwich is not None:
                    result = self.execute_sandwich(sandwich, action)
                    mev_results.append(result)

                    # Reduce victim's reward by their loss
                    adjusted_rewards[agent_id] = -result.victim_loss
                else:
                    adjusted_rewards[agent_id] = 0.0
            else:
                adjusted_rewards[agent_id] = 0.0

        return adjusted_rewards, mev_results

    def analyze_mev_vulnerability(
        self,
        action_history: Dict[str, List[Dict]],
        n_simulations: int = 100,
    ) -> Dict[str, Any]:
        """
        Analyze how vulnerable agents are to MEV.

        Args:
            action_history: Historical actions per agent
            n_simulations: Number of simulations

        Returns:
            Vulnerability analysis
        """
        vulnerability_scores = {}

        for agent_id, actions in action_history.items():
            if not actions:
                continue

            total_vulnerable = 0
            total_loss = 0.0

            for action in actions[-n_simulations:]:
                sandwich = self.detect_sandwich_opportunity(action, agent_id)
                if sandwich is not None:
                    total_vulnerable += 1
                    total_loss += sandwich.expected_profit

            vulnerability_scores[agent_id] = {
                "vulnerability_rate": total_vulnerable / len(actions) if actions else 0,
                "expected_loss": total_loss / len(actions) if actions else 0,
                "total_actions_analyzed": len(actions),
            }

        # Rank by vulnerability
        ranked = sorted(
            vulnerability_scores.items(),
            key=lambda x: x[1]["vulnerability_rate"],
            reverse=True,
        )

        return {
            "agent_vulnerabilities": vulnerability_scores,
            "most_vulnerable": ranked[0][0] if ranked else None,
            "least_vulnerable": ranked[-1][0] if ranked else None,
            "average_vulnerability": np.mean(
                [v["vulnerability_rate"] for v in vulnerability_scores.values()]
            ),
        }

    def get_statistics(self) -> Dict[str, Any]:
        """Get MEV simulation statistics."""
        if not self.attack_history:
            return {
                "total_attacks": 0,
                "successful_attacks": 0,
                "total_extracted": 0,
                "total_victim_losses": 0,
            }

        successful = [r for r in self.attack_history if r.success]

        return {
            "total_attacks": len(self.attack_history),
            "successful_attacks": len(successful),
            "success_rate": len(successful) / len(self.attack_history),
            "total_extracted": self.total_extracted,
            "total_victim_losses": self.total_victim_losses,
            "average_profit_per_attack": np.mean([r.net_profit for r in successful]) if successful else 0,
            "average_victim_loss": np.mean([r.victim_loss for r in self.attack_history]),
            "strategies_used": {
                strategy.value: len([r for r in self.attack_history if r.strategy == strategy])
                for strategy in MEVStrategy
            },
        }

    def reset(self) -> None:
        """Reset MEV simulator state."""
        self.total_extracted = 0.0
        self.total_victim_losses = 0.0
        self.attack_history.clear()
