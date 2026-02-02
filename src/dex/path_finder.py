"""
Graph-based arbitrage path finder.

Uses NetworkX to detect triangular and multi-hop arbitrage opportunities.
"""

from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Any
import networkx as nx
import numpy as np

from .simulator import DEXSimulator
from .cfmm import CFMM, SwapResult
from ..config import Config


@dataclass
class ArbitragePath:
    """Represents a potential arbitrage opportunity."""

    path_id: int
    start_token: str
    hops: List[Tuple[str, str, str]]  # [(pool_name, token_in, token_out), ...]
    estimated_profit_percent: float
    estimated_profit_usd: float
    estimated_gas_usd: float
    net_profit_usd: float
    confidence: float  # 0-1, based on slippage estimation
    path_length: int

    @property
    def is_profitable(self) -> bool:
        """Check if path is profitable after gas."""
        return self.net_profit_usd > 0

    def __repr__(self) -> str:
        tokens = [self.start_token] + [hop[2] for hop in self.hops]
        return f"ArbitragePath({' -> '.join(tokens)}, net={self.net_profit_usd:.2f} USD)"


class ArbitragePathFinder:
    """
    Graph-based arbitrage detection system.

    Builds a directed graph where:
    - Nodes = tokens (ETH, USDC, DAI, USDT)
    - Edges = pools (bidirectional, weighted by exchange rate)

    Finds profitable cycles using negative cycle detection adapted for trading.
    """

    def __init__(
        self,
        simulator: DEXSimulator,
        config: Optional[Config] = None,
        reference_amount: float = 100.0,
    ):
        """
        Initialize path finder.

        Args:
            simulator: DEX simulator instance
            config: Configuration
            reference_amount: USD amount for profit estimation
        """
        self.simulator = simulator
        self.config = config or Config()
        self.reference_amount = reference_amount

        # Build graph
        self.graph = nx.DiGraph()
        self._build_graph()

        # Cache for paths
        self._all_cycles: List[List[str]] = []
        self._path_id_counter: int = 0

    def _build_graph(self) -> None:
        """
        Build directed graph from pools.

        Each pool creates two directed edges (one for each swap direction).
        Edge weights represent -log(exchange_rate) for Bellman-Ford.
        """
        self.graph.clear()

        # Add all tokens as nodes
        for token in self.simulator.tokens:
            self.graph.add_node(token)

        # Add edges from pools
        for pool_name, pool in self.simulator.pools.items():
            # Edge: token_a -> token_b
            rate_a_to_b = pool.price_a_in_b * (1 - pool.fee_percent / 100)
            if rate_a_to_b > 0:
                weight_a_to_b = -np.log(rate_a_to_b)
                self.graph.add_edge(
                    pool.token_a,
                    pool.token_b,
                    pool=pool_name,
                    rate=rate_a_to_b,
                    weight=weight_a_to_b,
                    fee=pool.fee_percent,
                )

            # Edge: token_b -> token_a
            rate_b_to_a = pool.price_b_in_a * (1 - pool.fee_percent / 100)
            if rate_b_to_a > 0:
                weight_b_to_a = -np.log(rate_b_to_a)
                self.graph.add_edge(
                    pool.token_b,
                    pool.token_a,
                    pool=pool_name,
                    rate=rate_b_to_a,
                    weight=weight_b_to_a,
                    fee=pool.fee_percent,
                )

    def update(self) -> None:
        """Update graph edge weights based on current prices."""
        self._build_graph()

    def find_all_cycles(self, max_length: int = 4) -> List[List[str]]:
        """
        Find all simple cycles (potential arbitrage loops).

        Args:
            max_length: Maximum cycle length

        Returns:
            List of cycles, each as list of token symbols
        """
        cycles = []

        # Use NetworkX simple_cycles but filter by length
        try:
            for cycle in nx.simple_cycles(self.graph):
                if 2 < len(cycle) <= max_length:
                    cycles.append(cycle)
        except nx.NetworkXError:
            pass

        # Also manually find triangular arbitrage (most common)
        tokens = list(self.simulator.tokens)
        for i, t1 in enumerate(tokens):
            for j, t2 in enumerate(tokens):
                if i >= j:
                    continue
                for k, t3 in enumerate(tokens):
                    if j >= k:
                        continue

                    # Check if triangle exists
                    if (
                        self.graph.has_edge(t1, t2)
                        and self.graph.has_edge(t2, t3)
                        and self.graph.has_edge(t3, t1)
                    ):
                        triangle = [t1, t2, t3]
                        if triangle not in cycles:
                            cycles.append(triangle)

                    # Reverse direction
                    if (
                        self.graph.has_edge(t1, t3)
                        and self.graph.has_edge(t3, t2)
                        and self.graph.has_edge(t2, t1)
                    ):
                        triangle = [t1, t3, t2]
                        if triangle not in cycles:
                            cycles.append(triangle)

        self._all_cycles = cycles
        return cycles

    def _cycle_to_path(self, cycle: List[str]) -> List[Tuple[str, str, str]]:
        """
        Convert a cycle of tokens to a path of (pool, token_in, token_out) tuples.

        Args:
            cycle: List of tokens forming a cycle

        Returns:
            List of (pool_name, token_in, token_out) tuples
        """
        path = []
        n = len(cycle)

        for i in range(n):
            token_in = cycle[i]
            token_out = cycle[(i + 1) % n]

            # Find pool connecting these tokens
            edge_data = self.graph.get_edge_data(token_in, token_out)
            if edge_data:
                pool_name = edge_data["pool"]
                path.append((pool_name, token_in, token_out))

        return path

    def estimate_profit(
        self,
        path: List[Tuple[str, str, str]],
        amount_usd: float,
    ) -> Tuple[float, float, float]:
        """
        Estimate profit for a path without executing.

        Uses current pool states to simulate execution.

        Args:
            path: List of (pool_name, token_in, token_out)
            amount_usd: Starting amount in USD

        Returns:
            Tuple of (gross_profit_usd, net_profit_usd, confidence)
        """
        if not path:
            return 0.0, 0.0, 0.0

        # Convert USD to starting token
        start_token = path[0][1]
        token_price = self.simulator.token_prices_usd.get(start_token, 1.0)
        current_amount = amount_usd / token_price

        total_slippage = 0.0

        # Simulate each hop
        for pool_name, token_in, token_out in path:
            pool = self.simulator.get_pool(pool_name)
            if pool is None:
                return 0.0, -self.simulator.config.gas_cost_usd, 0.0

            # Calculate expected output
            if token_in == pool.token_a:
                reserve_in, reserve_out = pool.reserve_a, pool.reserve_b
            else:
                reserve_in, reserve_out = pool.reserve_b, pool.reserve_a

            result = CFMM.get_amount_out(current_amount, reserve_in, reserve_out, pool.fee_percent)
            current_amount = result.amount_out
            total_slippage += result.slippage_percent

            if current_amount <= 0:
                return 0.0, -self.simulator.config.gas_cost_usd, 0.0

        # Convert back to USD
        end_token = path[-1][2]
        end_price = self.simulator.token_prices_usd.get(end_token, 1.0)
        final_usd = current_amount * end_price

        gross_profit = final_usd - amount_usd
        gas_cost = self.simulator.config.gas_cost_usd * len(path)
        net_profit = gross_profit - gas_cost

        # Confidence based on slippage (lower slippage = higher confidence)
        avg_slippage = total_slippage / len(path) if path else 0
        confidence = max(0.0, 1.0 - avg_slippage / 10.0)  # 10% slippage = 0 confidence

        return gross_profit, net_profit, confidence

    def find_arbitrage_opportunities(
        self,
        min_profit_usd: float = 0.0,
        max_paths: int = 10,
        amount_usd: Optional[float] = None,
    ) -> List[ArbitragePath]:
        """
        Find and rank profitable arbitrage opportunities.

        Args:
            min_profit_usd: Minimum net profit threshold
            max_paths: Maximum number of paths to return
            amount_usd: Investment amount for estimation (default: reference_amount)

        Returns:
            List of ArbitragePath sorted by net profit (descending)
        """
        if amount_usd is None:
            amount_usd = self.reference_amount

        # Find all cycles
        cycles = self.find_all_cycles()

        opportunities = []

        for cycle in cycles:
            # Try both directions
            for direction in [cycle, cycle[::-1]]:
                path = self._cycle_to_path(direction)
                if not path:
                    continue

                gross_profit, net_profit, confidence = self.estimate_profit(path, amount_usd)

                if net_profit >= min_profit_usd:
                    gas_cost = self.simulator.config.gas_cost_usd * len(path)
                    profit_percent = (gross_profit / amount_usd * 100) if amount_usd > 0 else 0

                    arb_path = ArbitragePath(
                        path_id=self._path_id_counter,
                        start_token=direction[0],
                        hops=path,
                        estimated_profit_percent=profit_percent,
                        estimated_profit_usd=gross_profit,
                        estimated_gas_usd=gas_cost,
                        net_profit_usd=net_profit,
                        confidence=confidence,
                        path_length=len(path),
                    )
                    opportunities.append(arb_path)
                    self._path_id_counter += 1

        # Sort by net profit (descending)
        opportunities.sort(key=lambda x: x.net_profit_usd, reverse=True)

        # Remove duplicates (same path in different order)
        unique_paths = []
        seen_paths = set()

        for opp in opportunities:
            # Create a canonical representation
            path_key = tuple(sorted([h[0] for h in opp.hops]))
            if path_key not in seen_paths:
                seen_paths.add(path_key)
                unique_paths.append(opp)

        return unique_paths[:max_paths]

    def find_best_path_for_token(
        self,
        start_token: str,
        amount: float,
    ) -> Optional[ArbitragePath]:
        """
        Find the best arbitrage path starting from a specific token.

        Args:
            start_token: Token to start with
            amount: Amount of starting token

        Returns:
            Best ArbitragePath or None
        """
        token_price = self.simulator.token_prices_usd.get(start_token, 1.0)
        amount_usd = amount * token_price

        all_paths = self.find_arbitrage_opportunities(min_profit_usd=-float("inf"), amount_usd=amount_usd)

        # Filter to paths starting with the given token
        matching_paths = [p for p in all_paths if p.start_token == start_token]

        if matching_paths:
            return matching_paths[0]  # Already sorted by profit
        return None

    def get_path_execution_route(
        self,
        path: ArbitragePath,
    ) -> List[Tuple[str, str]]:
        """
        Convert ArbitragePath to execution format for DEXSimulator.

        Args:
            path: ArbitragePath object

        Returns:
            List of (pool_name, token_in) tuples for execute_arbitrage
        """
        return [(hop[0], hop[1]) for hop in path.hops]

    def detect_negative_cycles(self) -> List[List[str]]:
        """
        Detect negative cycles using Bellman-Ford.

        In our transformed graph, negative cycles = profitable arbitrage.

        Returns:
            List of tokens forming negative cycles
        """
        negative_cycles = []

        # Try from each node
        for source in self.graph.nodes():
            try:
                # Bellman-Ford returns predecessors if no negative cycle
                pred, dist = nx.bellman_ford_predecessor_and_distance(
                    self.graph, source, weight="weight"
                )
            except nx.NetworkXUnbounded:
                # Negative cycle detected - find it
                try:
                    cycle = nx.find_negative_cycle(self.graph, source, weight="weight")
                    if cycle not in negative_cycles:
                        negative_cycles.append(cycle)
                except nx.NetworkXError:
                    pass

        return negative_cycles

    def get_market_inefficiency_score(self) -> float:
        """
        Calculate overall market inefficiency score.

        Higher score = more arbitrage opportunities = less efficient market.

        Returns:
            Inefficiency score (0-1)
        """
        opportunities = self.find_arbitrage_opportunities(min_profit_usd=0.0)

        if not opportunities:
            return 0.0

        # Score based on total available profit and confidence
        total_profit = sum(p.net_profit_usd for p in opportunities if p.net_profit_usd > 0)
        avg_confidence = np.mean([p.confidence for p in opportunities]) if opportunities else 0

        # Normalize (assuming $100 profit = high inefficiency)
        profit_score = min(total_profit / 100.0, 1.0)

        return profit_score * avg_confidence

    def get_statistics(self) -> Dict[str, Any]:
        """Get path finder statistics."""
        opportunities = self.find_arbitrage_opportunities(min_profit_usd=-float("inf"))

        profitable = [p for p in opportunities if p.net_profit_usd > 0]

        return {
            "total_paths_analyzed": len(self._all_cycles) * 2,  # Both directions
            "profitable_paths": len(profitable),
            "unprofitable_paths": len(opportunities) - len(profitable),
            "best_opportunity_usd": profitable[0].net_profit_usd if profitable else 0,
            "total_available_profit_usd": sum(p.net_profit_usd for p in profitable),
            "avg_confidence": np.mean([p.confidence for p in profitable]) if profitable else 0,
            "market_inefficiency_score": self.get_market_inefficiency_score(),
        }
