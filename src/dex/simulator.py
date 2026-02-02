"""
DEX Simulator with multiple liquidity pools.

Manages Uniswap-like AMM pools with dynamic liquidity and price evolution.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from enum import Enum
import numpy as np

from .cfmm import CFMM, SwapResult
from ..config import DEXConfig, PoolConfig, Config


class ShockType(Enum):
    """Types of market shocks for robustness testing."""

    LIQUIDITY_SPIKE = "liquidity_spike"
    POOL_COLLAPSE = "pool_collapse"
    PRICE_JUMP = "price_jump"
    NETWORK_CONGESTION = "network_congestion"


@dataclass
class Pool:
    """Represents a single liquidity pool."""

    name: str
    token_a: str
    token_b: str
    reserve_a: float
    reserve_b: float
    fee_percent: float

    # Track initial state for reset
    initial_reserve_a: float = field(default=0.0)
    initial_reserve_b: float = field(default=0.0)

    # Statistics
    total_volume_a: float = field(default=0.0)
    total_volume_b: float = field(default=0.0)
    swap_count: int = field(default=0)

    def __post_init__(self):
        if self.initial_reserve_a == 0.0:
            self.initial_reserve_a = self.reserve_a
        if self.initial_reserve_b == 0.0:
            self.initial_reserve_b = self.reserve_b

    @property
    def k(self) -> float:
        """Constant product k."""
        return CFMM.get_k(self.reserve_a, self.reserve_b)

    @property
    def price_a_in_b(self) -> float:
        """Price of token A in terms of token B."""
        return CFMM.get_spot_price(self.reserve_a, self.reserve_b)

    @property
    def price_b_in_a(self) -> float:
        """Price of token B in terms of token A."""
        return CFMM.get_spot_price(self.reserve_b, self.reserve_a)

    def swap(self, amount_in: float, token_in: str) -> SwapResult:
        """
        Execute a swap on this pool.

        Args:
            amount_in: Amount of input token
            token_in: Symbol of input token

        Returns:
            SwapResult with execution details
        """
        if token_in == self.token_a:
            reserve_in, reserve_out = self.reserve_a, self.reserve_b
        elif token_in == self.token_b:
            reserve_in, reserve_out = self.reserve_b, self.reserve_a
        else:
            raise ValueError(f"Unknown token {token_in} for pool {self.name}")

        result = CFMM.get_amount_out(amount_in, reserve_in, reserve_out, self.fee_percent)

        # Update reserves
        if token_in == self.token_a:
            self.reserve_a = result.new_reserve_in
            self.reserve_b = result.new_reserve_out
            self.total_volume_a += amount_in
        else:
            self.reserve_b = result.new_reserve_in
            self.reserve_a = result.new_reserve_out
            self.total_volume_b += amount_in

        self.swap_count += 1

        return result

    def add_liquidity(self, amount_a: float, amount_b: Optional[float] = None) -> Tuple[float, float]:
        """
        Add liquidity to the pool.

        Args:
            amount_a: Amount of token A
            amount_b: Amount of token B (optional, calculated if not provided)

        Returns:
            Tuple of (actual_amount_a, actual_amount_b) added
        """
        new_a, new_b, actual_a, actual_b = CFMM.add_liquidity(
            self.reserve_a, self.reserve_b, amount_a, amount_b
        )
        self.reserve_a = new_a
        self.reserve_b = new_b
        return actual_a, actual_b

    def remove_liquidity(self, share_percent: float) -> Tuple[float, float]:
        """
        Remove liquidity from the pool.

        Args:
            share_percent: Percentage to remove (0-100)

        Returns:
            Tuple of (removed_a, removed_b)
        """
        new_a, new_b, removed_a, removed_b = CFMM.remove_liquidity(
            self.reserve_a, self.reserve_b, share_percent
        )
        self.reserve_a = new_a
        self.reserve_b = new_b
        return removed_a, removed_b

    def reset(self) -> None:
        """Reset pool to initial state."""
        self.reserve_a = self.initial_reserve_a
        self.reserve_b = self.initial_reserve_b
        self.total_volume_a = 0.0
        self.total_volume_b = 0.0
        self.swap_count = 0

    def get_state(self) -> Dict[str, Any]:
        """Get current pool state."""
        return {
            "name": self.name,
            "token_a": self.token_a,
            "token_b": self.token_b,
            "reserve_a": self.reserve_a,
            "reserve_b": self.reserve_b,
            "k": self.k,
            "price_a_in_b": self.price_a_in_b,
            "price_b_in_a": self.price_b_in_a,
            "fee_percent": self.fee_percent,
            "total_volume_a": self.total_volume_a,
            "total_volume_b": self.total_volume_b,
            "swap_count": self.swap_count,
        }


@dataclass
class ExecutionResult:
    """Result of executing an arbitrage path."""

    success: bool
    path_description: str
    initial_amount: float
    final_amount: float
    gross_profit: float
    gas_cost: float
    net_profit: float
    total_fees: float
    total_slippage_percent: float
    execution_trace: List[SwapResult] = field(default_factory=list)
    error_message: Optional[str] = None


class DEXSimulator:
    """
    Main DEX simulation engine.

    Manages multiple liquidity pools with:
    - Swap execution
    - Dynamic liquidity changes
    - Price drift simulation
    - Market shock injection
    """

    def __init__(self, config: Optional[DEXConfig] = None, seed: Optional[int] = None):
        """
        Initialize DEX simulator.

        Args:
            config: DEX configuration
            seed: Random seed for reproducibility
        """
        self.config = config or DEXConfig()
        self.rng = np.random.default_rng(seed)

        # Initialize pools
        self.pools: Dict[str, Pool] = {}
        self.tokens: set = set()
        self._initialize_pools()

        # Reference prices in USD (for PnL calculation)
        self.token_prices_usd: Dict[str, float] = {
            "ETH": 2000.0,
            "USDC": 1.0,
            "DAI": 1.0,
            "USDT": 1.0,
        }

        # Simulation state
        self.current_step: int = 0
        self.total_gas_cost: float = 0.0

        # Event history
        self.events: List[Dict] = []

    def _initialize_pools(self) -> None:
        """Create pools from configuration."""
        for pool_config in self.config.pools:
            pool = Pool(
                name=pool_config.name,
                token_a=pool_config.token_a,
                token_b=pool_config.token_b,
                reserve_a=pool_config.initial_reserve_a,
                reserve_b=pool_config.initial_reserve_b,
                fee_percent=pool_config.fee_percent,
            )
            self.pools[pool_config.name] = pool
            self.tokens.add(pool_config.token_a)
            self.tokens.add(pool_config.token_b)

    def get_pool(self, name: str) -> Optional[Pool]:
        """Get pool by name."""
        return self.pools.get(name)

    def get_state(self) -> Dict[str, Any]:
        """
        Get current state of all pools.

        Returns:
            Dict with pool_states, token_prices, and aggregate metrics
        """
        pool_states = {name: pool.get_state() for name, pool in self.pools.items()}

        # Calculate total liquidity
        total_liquidity_usd = 0.0
        for pool in self.pools.values():
            price_a = self.token_prices_usd.get(pool.token_a, 1.0)
            price_b = self.token_prices_usd.get(pool.token_b, 1.0)
            total_liquidity_usd += CFMM.calculate_liquidity_value(
                pool.reserve_a, pool.reserve_b, price_a, price_b
            )

        return {
            "pool_states": pool_states,
            "token_prices_usd": self.token_prices_usd.copy(),
            "total_liquidity_usd": total_liquidity_usd,
            "current_step": self.current_step,
            "total_gas_cost": self.total_gas_cost,
        }

    def get_all_prices(self) -> Dict[str, Dict[str, float]]:
        """
        Get price matrix from all pools.

        Returns:
            Nested dict: {pool_name: {token_a: price, token_b: price}}
        """
        prices = {}
        for name, pool in self.pools.items():
            prices[name] = {
                pool.token_a: pool.price_a_in_b,
                pool.token_b: pool.price_b_in_a,
            }
        return prices

    def execute_swap(
        self,
        pool_name: str,
        amount_in: float,
        token_in: str,
    ) -> SwapResult:
        """
        Execute a swap on specified pool.

        Args:
            pool_name: Name of the pool
            amount_in: Amount of input token
            token_in: Symbol of input token

        Returns:
            SwapResult with execution details
        """
        pool = self.pools.get(pool_name)
        if pool is None:
            raise ValueError(f"Pool {pool_name} not found")

        result = pool.swap(amount_in, token_in)

        # Log event
        self.events.append({
            "type": "swap",
            "step": self.current_step,
            "pool": pool_name,
            "token_in": token_in,
            "amount_in": amount_in,
            "amount_out": result.amount_out,
            "price_impact": result.price_impact_percent,
        })

        return result

    def execute_arbitrage(
        self,
        path: List[Tuple[str, str]],  # [(pool_name, token_in), ...]
        initial_amount: float,
    ) -> ExecutionResult:
        """
        Execute a multi-hop arbitrage path.

        Args:
            path: List of (pool_name, token_in) tuples
            initial_amount: Starting amount of first token

        Returns:
            ExecutionResult with full execution details
        """
        if not path:
            return ExecutionResult(
                success=False,
                path_description="empty",
                initial_amount=initial_amount,
                final_amount=0,
                gross_profit=0,
                gas_cost=0,
                net_profit=0,
                total_fees=0,
                total_slippage_percent=0,
                error_message="Empty path",
            )

        # Build path description
        path_tokens = []
        first_pool = self.pools.get(path[0][0])
        if first_pool:
            path_tokens.append(path[0][1])

        for pool_name, token_in in path:
            pool = self.pools.get(pool_name)
            if pool:
                token_out = pool.token_b if token_in == pool.token_a else pool.token_a
                path_tokens.append(token_out)

        path_description = " -> ".join(path_tokens)

        # Execute swaps
        current_amount = initial_amount
        execution_trace = []
        total_fees = 0.0
        total_slippage = 0.0

        try:
            for pool_name, token_in in path:
                pool = self.pools.get(pool_name)
                if pool is None:
                    return ExecutionResult(
                        success=False,
                        path_description=path_description,
                        initial_amount=initial_amount,
                        final_amount=current_amount,
                        gross_profit=0,
                        gas_cost=self.config.gas_cost_usd,
                        net_profit=-self.config.gas_cost_usd,
                        total_fees=total_fees,
                        total_slippage_percent=total_slippage,
                        execution_trace=execution_trace,
                        error_message=f"Pool {pool_name} not found",
                    )

                result = pool.swap(current_amount, token_in)
                execution_trace.append(result)

                if result.amount_out <= 0:
                    return ExecutionResult(
                        success=False,
                        path_description=path_description,
                        initial_amount=initial_amount,
                        final_amount=0,
                        gross_profit=-initial_amount,
                        gas_cost=self.config.gas_cost_usd,
                        net_profit=-initial_amount - self.config.gas_cost_usd,
                        total_fees=total_fees,
                        total_slippage_percent=total_slippage,
                        execution_trace=execution_trace,
                        error_message="Swap returned zero output",
                    )

                current_amount = result.amount_out
                total_fees += result.fee_paid
                total_slippage += result.slippage_percent

        except Exception as e:
            return ExecutionResult(
                success=False,
                path_description=path_description,
                initial_amount=initial_amount,
                final_amount=current_amount,
                gross_profit=0,
                gas_cost=self.config.gas_cost_usd,
                net_profit=-self.config.gas_cost_usd,
                total_fees=total_fees,
                total_slippage_percent=total_slippage,
                execution_trace=execution_trace,
                error_message=str(e),
            )

        # Calculate profit
        gas_cost = self.config.gas_cost_usd * len(path)
        self.total_gas_cost += gas_cost

        gross_profit = current_amount - initial_amount
        net_profit = gross_profit - gas_cost

        # Log event
        self.events.append({
            "type": "arbitrage",
            "step": self.current_step,
            "path": path_description,
            "initial_amount": initial_amount,
            "final_amount": current_amount,
            "net_profit": net_profit,
        })

        return ExecutionResult(
            success=True,
            path_description=path_description,
            initial_amount=initial_amount,
            final_amount=current_amount,
            gross_profit=gross_profit,
            gas_cost=gas_cost,
            net_profit=net_profit,
            total_fees=total_fees,
            total_slippage_percent=total_slippage / len(path) if path else 0,
            execution_trace=execution_trace,
        )

    def step(self, dt: float = 1.0) -> Dict[str, Any]:
        """
        Advance simulation by one timestep.

        Simulates:
        - Random price drift (external market trades)
        - LP liquidity changes

        Args:
            dt: Time step size

        Returns:
            Dict of events that occurred this step
        """
        step_events = []

        # Price drift from external trades
        for pool in self.pools.values():
            # Simulate external trading activity with small random swaps
            if self.rng.random() < 0.3:  # 30% chance of external trade
                drift = self.rng.normal(0, self.config.price_drift_std)

                # Apply drift as if external trader bought/sold
                if drift > 0:
                    # Buying token_a (increases price_a_in_b)
                    amount = abs(drift) * pool.reserve_b * 0.01
                    if amount > 0:
                        pool.swap(amount, pool.token_b)
                else:
                    # Selling token_a (decreases price_a_in_b)
                    amount = abs(drift) * pool.reserve_a * 0.01
                    if amount > 0:
                        pool.swap(amount, pool.token_a)

        # LP liquidity changes
        for pool in self.pools.values():
            if self.rng.random() < self.config.liquidity_update_prob:
                change_pct = self.rng.uniform(*self.config.liquidity_change_range)

                if change_pct > 0:
                    # Add liquidity
                    amount_a = pool.reserve_a * change_pct
                    pool.add_liquidity(amount_a)
                    step_events.append({
                        "type": "liquidity_add",
                        "pool": pool.name,
                        "change_percent": change_pct * 100,
                    })
                else:
                    # Remove liquidity
                    pool.remove_liquidity(abs(change_pct) * 100)
                    step_events.append({
                        "type": "liquidity_remove",
                        "pool": pool.name,
                        "change_percent": change_pct * 100,
                    })

        # Update ETH price based on pool prices (weighted average)
        eth_prices = []
        for pool in self.pools.values():
            if pool.token_a == "ETH":
                if pool.token_b in ["USDC", "USDT", "DAI"]:
                    eth_prices.append(pool.price_a_in_b)
            elif pool.token_b == "ETH":
                if pool.token_a in ["USDC", "USDT", "DAI"]:
                    eth_prices.append(pool.price_b_in_a)

        if eth_prices:
            self.token_prices_usd["ETH"] = np.mean(eth_prices)

        self.current_step += 1

        return {
            "step": self.current_step,
            "events": step_events,
        }

    def reset(self, seed: Optional[int] = None) -> None:
        """
        Reset simulator to initial state.

        Args:
            seed: Optional new random seed
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        for pool in self.pools.values():
            pool.reset()

        self.token_prices_usd = {
            "ETH": 2000.0,
            "USDC": 1.0,
            "DAI": 1.0,
            "USDT": 1.0,
        }

        self.current_step = 0
        self.total_gas_cost = 0.0
        self.events = []

    def inject_shock(self, shock_type: ShockType, **kwargs) -> Dict[str, Any]:
        """
        Inject market shock for robustness testing.

        Args:
            shock_type: Type of shock
            **kwargs: Additional parameters

        Returns:
            Dict with shock details
        """
        result = {"type": shock_type.value, "step": self.current_step}

        if shock_type == ShockType.LIQUIDITY_SPIKE:
            # Double liquidity in specified or random pool
            pool_name = kwargs.get("pool_name")
            if pool_name is None:
                pool_name = self.rng.choice(list(self.pools.keys()))
            pool = self.pools[pool_name]

            multiplier = kwargs.get("multiplier", 2.0)
            pool.reserve_a *= multiplier
            pool.reserve_b *= multiplier

            result["pool"] = pool_name
            result["multiplier"] = multiplier

        elif shock_type == ShockType.POOL_COLLAPSE:
            # 90% liquidity drain (simulating flash loan attack)
            pool_name = kwargs.get("pool_name")
            if pool_name is None:
                pool_name = self.rng.choice(list(self.pools.keys()))
            pool = self.pools[pool_name]

            drain_percent = kwargs.get("drain_percent", 90)
            remaining = 1 - (drain_percent / 100)
            pool.reserve_a *= remaining
            pool.reserve_b *= remaining

            result["pool"] = pool_name
            result["drain_percent"] = drain_percent

        elif shock_type == ShockType.PRICE_JUMP:
            # Sudden price jump in ETH
            direction = kwargs.get("direction", "down")
            magnitude = kwargs.get("magnitude", 0.05)  # 5% default

            multiplier = 1 - magnitude if direction == "down" else 1 + magnitude

            # Apply to all ETH pools
            for pool in self.pools.values():
                if pool.token_a == "ETH":
                    pool.reserve_b *= multiplier
                elif pool.token_b == "ETH":
                    pool.reserve_a *= multiplier

            self.token_prices_usd["ETH"] *= multiplier

            result["direction"] = direction
            result["magnitude"] = magnitude

        elif shock_type == ShockType.NETWORK_CONGESTION:
            # Increase gas costs
            multiplier = kwargs.get("multiplier", 3.0)
            self.config.gas_cost_usd *= multiplier

            result["gas_multiplier"] = multiplier
            result["new_gas_cost"] = self.config.gas_cost_usd

        # Log event
        self.events.append({
            "type": "shock",
            "shock_type": shock_type.value,
            "step": self.current_step,
            **result,
        })

        return result

    def get_pool_liquidity_usd(self, pool_name: str) -> float:
        """Get total liquidity value of a pool in USD."""
        pool = self.pools.get(pool_name)
        if pool is None:
            return 0.0

        price_a = self.token_prices_usd.get(pool.token_a, 1.0)
        price_b = self.token_prices_usd.get(pool.token_b, 1.0)

        return CFMM.calculate_liquidity_value(
            pool.reserve_a, pool.reserve_b, price_a, price_b
        )

    def get_metrics(self) -> Dict[str, Any]:
        """Get aggregate simulator metrics."""
        total_swaps = sum(p.swap_count for p in self.pools.values())
        total_volume = sum(
            p.total_volume_a * self.token_prices_usd.get(p.token_a, 1.0) +
            p.total_volume_b * self.token_prices_usd.get(p.token_b, 1.0)
            for p in self.pools.values()
        )

        return {
            "total_swaps": total_swaps,
            "total_volume_usd": total_volume,
            "total_gas_cost_usd": self.total_gas_cost,
            "current_step": self.current_step,
            "num_pools": len(self.pools),
            "num_tokens": len(self.tokens),
        }
