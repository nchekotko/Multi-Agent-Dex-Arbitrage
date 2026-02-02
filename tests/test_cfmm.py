"""
Tests for CFMM math module.
"""

import pytest
import numpy as np
from src.dex.cfmm import CFMM, SwapResult


class TestCFMM:
    """Test CFMM calculations."""

    def test_constant_product(self):
        """Test that k = x * y."""
        reserve_a = 1000.0
        reserve_b = 2000.0
        k = CFMM.get_k(reserve_a, reserve_b)
        assert k == reserve_a * reserve_b

    def test_spot_price(self):
        """Test spot price calculation."""
        reserve_a = 1000.0
        reserve_b = 2000.0
        price = CFMM.get_spot_price(reserve_a, reserve_b)
        assert price == reserve_b / reserve_a
        assert price == 2.0

    def test_spot_price_zero_reserve(self):
        """Test spot price with zero reserve."""
        price = CFMM.get_spot_price(0.0, 1000.0)
        assert price == 0.0

    def test_swap_output(self):
        """Test swap output calculation."""
        reserve_in = 10000.0
        reserve_out = 20000.0
        amount_in = 100.0
        fee_percent = 0.3

        result = CFMM.get_amount_out(amount_in, reserve_in, reserve_out, fee_percent)

        assert isinstance(result, SwapResult)
        assert result.amount_in == amount_in
        assert result.amount_out > 0
        assert result.amount_out < amount_in * (reserve_out / reserve_in)  # Less than spot price
        assert result.fee_paid > 0
        assert result.price_impact_percent >= 0

    def test_swap_zero_amount(self):
        """Test swap with zero input."""
        result = CFMM.get_amount_out(0.0, 1000.0, 2000.0, 0.3)
        assert result.amount_out == 0.0
        assert result.fee_paid == 0.0

    def test_swap_preserves_k_approximately(self):
        """Test that k is approximately preserved after swap."""
        reserve_in = 10000.0
        reserve_out = 20000.0
        amount_in = 100.0

        k_before = reserve_in * reserve_out

        result = CFMM.get_amount_out(amount_in, reserve_in, reserve_out, 0.3)

        # After swap, k should be approximately the same (slightly higher due to fees)
        k_after = result.new_reserve_in * result.new_reserve_out
        assert k_after >= k_before * 0.99  # Allow small tolerance

    def test_price_impact_increases_with_size(self):
        """Test that larger swaps have more price impact."""
        reserve_in = 10000.0
        reserve_out = 20000.0

        small_result = CFMM.get_amount_out(10.0, reserve_in, reserve_out, 0.3)
        large_result = CFMM.get_amount_out(1000.0, reserve_in, reserve_out, 0.3)

        assert large_result.price_impact_percent > small_result.price_impact_percent

    def test_get_amount_in(self):
        """Test reverse calculation."""
        reserve_in = 10000.0
        reserve_out = 20000.0
        amount_out = 100.0

        amount_in = CFMM.get_amount_in(amount_out, reserve_in, reserve_out, 0.3)

        assert amount_in is not None
        assert amount_in > 0

        # Verify by forward calculation
        result = CFMM.get_amount_out(amount_in, reserve_in, reserve_out, 0.3)
        assert abs(result.amount_out - amount_out) < 0.01  # Small tolerance

    def test_get_amount_in_impossible(self):
        """Test reverse calculation with impossible amount."""
        reserve_in = 10000.0
        reserve_out = 20000.0

        # Can't get more than the reserve
        amount_in = CFMM.get_amount_in(reserve_out * 2, reserve_in, reserve_out, 0.3)
        assert amount_in is None

    def test_add_liquidity(self):
        """Test adding liquidity."""
        reserve_a = 1000.0
        reserve_b = 2000.0

        new_a, new_b, actual_a, actual_b = CFMM.add_liquidity(
            reserve_a, reserve_b, 100.0, None
        )

        assert new_a > reserve_a
        assert new_b > reserve_b
        # Ratio should be preserved
        assert abs((new_a / new_b) - (reserve_a / reserve_b)) < 0.01

    def test_remove_liquidity(self):
        """Test removing liquidity."""
        reserve_a = 1000.0
        reserve_b = 2000.0

        new_a, new_b, removed_a, removed_b = CFMM.remove_liquidity(
            reserve_a, reserve_b, 10.0  # 10%
        )

        assert new_a == reserve_a * 0.9
        assert new_b == reserve_b * 0.9
        assert removed_a == reserve_a * 0.1
        assert removed_b == reserve_b * 0.1

    def test_slippage_calculation(self):
        """Test slippage calculation in SwapResult."""
        reserve_in = 10000.0
        reserve_out = 20000.0
        amount_in = 500.0

        result = CFMM.get_amount_out(amount_in, reserve_in, reserve_out, 0.3)

        # Slippage should be positive for any non-trivial swap
        assert result.slippage_percent >= 0


class TestCFMMEdgeCases:
    """Test edge cases for CFMM."""

    def test_very_small_swap(self):
        """Test with very small swap amount."""
        result = CFMM.get_amount_out(0.0001, 10000.0, 20000.0, 0.3)
        assert result.amount_out > 0
        assert result.price_impact_percent < 0.01

    def test_very_large_swap(self):
        """Test with very large swap (relative to reserves)."""
        reserve = 10000.0
        result = CFMM.get_amount_out(reserve * 0.5, reserve, reserve * 2, 0.3)

        assert result.amount_out > 0
        assert result.price_impact_percent > 10  # Significant impact

    def test_different_fee_levels(self):
        """Test different fee levels affect output."""
        reserve_in = 10000.0
        reserve_out = 20000.0
        amount_in = 100.0

        result_low = CFMM.get_amount_out(amount_in, reserve_in, reserve_out, 0.1)
        result_high = CFMM.get_amount_out(amount_in, reserve_in, reserve_out, 1.0)

        # Higher fees = less output
        assert result_low.amount_out > result_high.amount_out
        assert result_low.fee_paid < result_high.fee_paid
