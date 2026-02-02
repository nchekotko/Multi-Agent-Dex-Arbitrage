"""
Constant Function Market Maker (CFMM) mathematics.

Implements Uniswap v2 style x*y=k constant product formula.
"""

from dataclasses import dataclass
from typing import Tuple, Optional
import numpy as np


@dataclass
class SwapResult:
    """Result of a swap execution."""

    amount_in: float
    amount_out: float
    fee_paid: float
    price_impact_percent: float
    execution_price: float
    spot_price_before: float
    spot_price_after: float
    new_reserve_in: float
    new_reserve_out: float

    @property
    def slippage_percent(self) -> float:
        """Calculate slippage as difference from spot price."""
        if self.spot_price_before == 0:
            return 0.0
        expected_out = self.amount_in * self.spot_price_before
        if expected_out == 0:
            return 0.0
        return ((expected_out - self.amount_out) / expected_out) * 100


class CFMM:
    """
    Constant Function Market Maker math utilities.

    Implements Uniswap v2 formula: x * y = k

    Where:
        x = reserve of token A
        y = reserve of token B
        k = constant product

    Swap formula with fees:
        amount_out = (reserve_out * amount_in * (1 - fee)) / (reserve_in + amount_in * (1 - fee))
    """

    @staticmethod
    def get_k(reserve_a: float, reserve_b: float) -> float:
        """
        Calculate constant product k.

        Args:
            reserve_a: Reserve of token A
            reserve_b: Reserve of token B

        Returns:
            Constant product k = reserve_a * reserve_b
        """
        return reserve_a * reserve_b

    @staticmethod
    def get_spot_price(reserve_in: float, reserve_out: float) -> float:
        """
        Get instantaneous spot price (output per unit input).

        Args:
            reserve_in: Reserve of input token
            reserve_out: Reserve of output token

        Returns:
            Spot price = reserve_out / reserve_in
        """
        if reserve_in == 0:
            return 0.0
        return reserve_out / reserve_in

    @staticmethod
    def get_amount_out(
        amount_in: float,
        reserve_in: float,
        reserve_out: float,
        fee_percent: float = 0.3,
    ) -> SwapResult:
        """
        Calculate output amount for a swap using Uniswap v2 formula.

        Formula:
            fee_multiplier = 1 - fee_percent/100
            amount_in_with_fee = amount_in * fee_multiplier
            amount_out = (reserve_out * amount_in_with_fee) / (reserve_in + amount_in_with_fee)

        Args:
            amount_in: Amount of input token
            reserve_in: Reserve of input token before swap
            reserve_out: Reserve of output token before swap
            fee_percent: Fee percentage (default 0.3%)

        Returns:
            SwapResult with all execution details
        """
        if amount_in <= 0:
            return SwapResult(
                amount_in=0,
                amount_out=0,
                fee_paid=0,
                price_impact_percent=0,
                execution_price=0,
                spot_price_before=CFMM.get_spot_price(reserve_in, reserve_out),
                spot_price_after=CFMM.get_spot_price(reserve_in, reserve_out),
                new_reserve_in=reserve_in,
                new_reserve_out=reserve_out,
            )

        if reserve_in <= 0 or reserve_out <= 0:
            return SwapResult(
                amount_in=amount_in,
                amount_out=0,
                fee_paid=0,
                price_impact_percent=100.0,
                execution_price=0,
                spot_price_before=0,
                spot_price_after=0,
                new_reserve_in=reserve_in,
                new_reserve_out=reserve_out,
            )

        # Calculate fee
        fee_multiplier = 1.0 - (fee_percent / 100.0)
        amount_in_with_fee = amount_in * fee_multiplier
        fee_paid = amount_in * (fee_percent / 100.0)

        # Uniswap v2 swap formula
        numerator = reserve_out * amount_in_with_fee
        denominator = reserve_in + amount_in_with_fee
        amount_out = numerator / denominator

        # Calculate new reserves
        new_reserve_in = reserve_in + amount_in
        new_reserve_out = reserve_out - amount_out

        # Calculate prices
        spot_price_before = CFMM.get_spot_price(reserve_in, reserve_out)
        spot_price_after = CFMM.get_spot_price(new_reserve_in, new_reserve_out)

        # Execution price (what you actually got per unit input)
        execution_price = amount_out / amount_in if amount_in > 0 else 0

        # Price impact
        if spot_price_before > 0:
            price_impact = abs(spot_price_after - spot_price_before) / spot_price_before * 100
        else:
            price_impact = 0.0

        return SwapResult(
            amount_in=amount_in,
            amount_out=amount_out,
            fee_paid=fee_paid,
            price_impact_percent=price_impact,
            execution_price=execution_price,
            spot_price_before=spot_price_before,
            spot_price_after=spot_price_after,
            new_reserve_in=new_reserve_in,
            new_reserve_out=new_reserve_out,
        )

    @staticmethod
    def get_amount_in(
        amount_out: float,
        reserve_in: float,
        reserve_out: float,
        fee_percent: float = 0.3,
    ) -> Optional[float]:
        """
        Calculate required input amount to get exact output (reverse calculation).

        Formula:
            amount_in = (reserve_in * amount_out) / ((reserve_out - amount_out) * (1 - fee))

        Args:
            amount_out: Desired output amount
            reserve_in: Reserve of input token
            reserve_out: Reserve of output token
            fee_percent: Fee percentage (default 0.3%)

        Returns:
            Required input amount, or None if impossible
        """
        if amount_out <= 0:
            return 0.0

        if amount_out >= reserve_out:
            return None  # Cannot extract more than reserve

        fee_multiplier = 1.0 - (fee_percent / 100.0)
        numerator = reserve_in * amount_out
        denominator = (reserve_out - amount_out) * fee_multiplier

        if denominator <= 0:
            return None

        return numerator / denominator

    @staticmethod
    def get_optimal_arbitrage_amount(
        reserve_a1: float,
        reserve_b1: float,
        reserve_a2: float,
        reserve_b2: float,
        fee_percent: float = 0.3,
    ) -> Tuple[float, float]:
        """
        Calculate optimal arbitrage amount for two-pool triangular arbitrage.

        When price(pool1) < price(pool2), buy from pool1 and sell to pool2.

        Args:
            reserve_a1: Token A reserve in pool 1
            reserve_b1: Token B reserve in pool 1
            reserve_a2: Token A reserve in pool 2
            reserve_b2: Token B reserve in pool 2
            fee_percent: Fee percentage

        Returns:
            Tuple of (optimal_amount, expected_profit)
        """
        fee_mult = 1.0 - (fee_percent / 100.0)

        # Prices: price of A in terms of B
        price1 = reserve_b1 / reserve_a1 if reserve_a1 > 0 else float("inf")
        price2 = reserve_b2 / reserve_a2 if reserve_a2 > 0 else float("inf")

        if price1 >= price2:
            return 0.0, 0.0  # No arbitrage opportunity

        # Optimal amount formula (simplified for two pools)
        # This is a quadratic optimization problem
        # For simplicity, use binary search to find optimal

        def calculate_profit(amount: float) -> float:
            if amount <= 0:
                return 0.0

            # Buy A with B from pool1
            swap1 = CFMM.get_amount_out(amount, reserve_b1, reserve_a1, fee_percent)
            a_received = swap1.amount_out

            # Sell A for B in pool2
            swap2 = CFMM.get_amount_out(a_received, reserve_a2, reserve_b2, fee_percent)
            b_received = swap2.amount_out

            return b_received - amount

        # Binary search for optimal amount
        low, high = 0.0, min(reserve_b1 * 0.1, reserve_a2 * price2 * 0.1)
        best_amount, best_profit = 0.0, 0.0

        for _ in range(50):  # 50 iterations for precision
            mid1 = low + (high - low) / 3
            mid2 = high - (high - low) / 3

            profit1 = calculate_profit(mid1)
            profit2 = calculate_profit(mid2)

            if profit1 < profit2:
                low = mid1
                if profit2 > best_profit:
                    best_profit = profit2
                    best_amount = mid2
            else:
                high = mid2
                if profit1 > best_profit:
                    best_profit = profit1
                    best_amount = mid1

        return best_amount, best_profit

    @staticmethod
    def simulate_multi_hop_swap(
        path: list,  # List of (reserve_in, reserve_out, fee_percent) tuples
        initial_amount: float,
    ) -> Tuple[float, float, list]:
        """
        Simulate a multi-hop swap through multiple pools.

        Args:
            path: List of tuples (reserve_in, reserve_out, fee_percent) for each hop
            initial_amount: Starting amount

        Returns:
            Tuple of (final_amount, total_fees, list of SwapResults)
        """
        current_amount = initial_amount
        total_fees = 0.0
        swap_results = []

        for reserve_in, reserve_out, fee_percent in path:
            result = CFMM.get_amount_out(current_amount, reserve_in, reserve_out, fee_percent)
            swap_results.append(result)
            current_amount = result.amount_out
            total_fees += result.fee_paid

        return current_amount, total_fees, swap_results

    @staticmethod
    def calculate_liquidity_value(
        reserve_a: float,
        reserve_b: float,
        price_a_usd: float,
        price_b_usd: float,
    ) -> float:
        """
        Calculate total liquidity value in USD.

        Args:
            reserve_a: Reserve of token A
            reserve_b: Reserve of token B
            price_a_usd: Price of token A in USD
            price_b_usd: Price of token B in USD

        Returns:
            Total liquidity value in USD
        """
        return reserve_a * price_a_usd + reserve_b * price_b_usd

    @staticmethod
    def add_liquidity(
        reserve_a: float,
        reserve_b: float,
        amount_a: float,
        amount_b: Optional[float] = None,
    ) -> Tuple[float, float, float, float]:
        """
        Add liquidity to pool maintaining price ratio.

        If amount_b is not specified, calculates required amount_b to maintain ratio.

        Args:
            reserve_a: Current reserve A
            reserve_b: Current reserve B
            amount_a: Amount of token A to add
            amount_b: Amount of token B to add (optional)

        Returns:
            Tuple of (new_reserve_a, new_reserve_b, actual_amount_a, actual_amount_b)
        """
        if reserve_a == 0 or reserve_b == 0:
            # Initial liquidity - accept any ratio
            if amount_b is None:
                amount_b = amount_a  # Default 1:1 for initial
            return reserve_a + amount_a, reserve_b + amount_b, amount_a, amount_b

        # Calculate required ratio
        ratio = reserve_b / reserve_a

        if amount_b is None:
            amount_b = amount_a * ratio

        # Maintain ratio - use the limiting token
        required_b = amount_a * ratio
        required_a = amount_b / ratio

        if required_b <= amount_b:
            actual_a = amount_a
            actual_b = required_b
        else:
            actual_a = required_a
            actual_b = amount_b

        return reserve_a + actual_a, reserve_b + actual_b, actual_a, actual_b

    @staticmethod
    def remove_liquidity(
        reserve_a: float,
        reserve_b: float,
        share_percent: float,
    ) -> Tuple[float, float, float, float]:
        """
        Remove liquidity from pool.

        Args:
            reserve_a: Current reserve A
            reserve_b: Current reserve B
            share_percent: Percentage of liquidity to remove (0-100)

        Returns:
            Tuple of (new_reserve_a, new_reserve_b, removed_a, removed_b)
        """
        share = min(max(share_percent, 0), 100) / 100.0

        removed_a = reserve_a * share
        removed_b = reserve_b * share

        new_reserve_a = reserve_a - removed_a
        new_reserve_b = reserve_b - removed_b

        return new_reserve_a, new_reserve_b, removed_a, removed_b
