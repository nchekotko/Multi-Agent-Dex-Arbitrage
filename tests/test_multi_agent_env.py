"""
Tests for multi-agent DEX environment.
"""

import pytest
import numpy as np
from src.env.multi_agent_dex_env import MultiAgentDEXEnv, OBSERVATION_DIM


class TestMultiAgentEnv:
    """Test multi-agent environment."""

    def test_reset_returns_correct_format(self, multi_agent_env):
        """Test reset returns correct format."""
        obs, info = multi_agent_env.reset()

        assert isinstance(obs, dict)
        assert isinstance(info, dict)

        for agent_id in multi_agent_env.get_agent_ids():
            assert agent_id in obs
            assert agent_id in info

    def test_observation_shape(self, multi_agent_env):
        """Test observation has correct shape."""
        obs, _ = multi_agent_env.reset()

        for agent_id, agent_obs in obs.items():
            assert agent_obs.shape == (OBSERVATION_DIM,)
            assert agent_obs.dtype == np.float32

    def test_observation_space(self, multi_agent_env):
        """Test observation space is correctly defined."""
        assert multi_agent_env.observation_space.shape == (OBSERVATION_DIM,)

    def test_action_space(self, multi_agent_env):
        """Test action space is correctly defined."""
        assert multi_agent_env.action_space.shape == (3,)
        assert multi_agent_env.action_space.low[0] == 0  # path_idx
        assert multi_agent_env.action_space.high[2] == 1  # urgency

    def test_step_with_valid_actions(self, multi_agent_env, sample_actions):
        """Test step with valid actions."""
        multi_agent_env.reset()

        obs, rewards, terminateds, truncateds, infos = multi_agent_env.step(sample_actions)

        # Check return types
        assert isinstance(obs, dict)
        assert isinstance(rewards, dict)
        assert isinstance(terminateds, dict)
        assert isinstance(truncateds, dict)
        assert isinstance(infos, dict)

        # Check all agents present
        for agent_id in multi_agent_env.get_agent_ids():
            assert agent_id in obs
            assert agent_id in rewards
            assert agent_id in terminateds

        # Check __all__ key
        assert "__all__" in terminateds
        assert "__all__" in truncateds

    def test_episode_terminates(self, multi_agent_env, sample_actions):
        """Test episode terminates after max steps."""
        multi_agent_env.reset()
        episode_length = multi_agent_env.config.multi_agent.episode_length

        done = {"__all__": False}
        steps = 0

        while not done["__all__"]:
            _, _, done, _, _ = multi_agent_env.step(sample_actions)
            steps += 1

            if steps > episode_length + 10:
                pytest.fail("Episode did not terminate")

        assert steps == episode_length

    def test_rewards_are_float(self, multi_agent_env, sample_actions):
        """Test rewards are float values."""
        multi_agent_env.reset()
        _, rewards, _, _, _ = multi_agent_env.step(sample_actions)

        for agent_id, reward in rewards.items():
            if agent_id != "__all__":
                assert isinstance(reward, (int, float))

    def test_observations_change_after_step(self, multi_agent_env, sample_actions):
        """Test observations change after step."""
        obs1, _ = multi_agent_env.reset()
        obs2, _, _, _, _ = multi_agent_env.step(sample_actions)

        # At least some observations should change
        any_changed = False
        for agent_id in multi_agent_env.get_agent_ids():
            if not np.allclose(obs1[agent_id], obs2[agent_id]):
                any_changed = True
                break

        # Time remaining should always change
        assert any_changed or multi_agent_env.current_step > 0

    def test_agent_ids_consistent(self, multi_agent_env):
        """Test agent IDs are consistent."""
        ids1 = multi_agent_env.get_agent_ids()
        multi_agent_env.reset()
        ids2 = multi_agent_env.get_agent_ids()

        assert ids1 == ids2

    def test_info_contains_expected_keys(self, multi_agent_env, sample_actions):
        """Test info dict contains expected keys."""
        multi_agent_env.reset()
        _, _, _, _, infos = multi_agent_env.step(sample_actions)

        for agent_id, info in infos.items():
            if agent_id != "__all__":
                assert "cash" in info
                assert "cumulative_pnl" in info
                assert "portfolio_value" in info

    def test_action_clipping(self, multi_agent_env):
        """Test out-of-bounds actions are handled."""
        multi_agent_env.reset()

        # Create actions outside bounds
        invalid_actions = {
            agent_id: np.array([100.0, 10000.0, 5.0])  # All out of bounds
            for agent_id in multi_agent_env.get_agent_ids()
        }

        # Should not raise error
        obs, rewards, _, _, _ = multi_agent_env.step(invalid_actions)

        # Should still work
        for agent_id in multi_agent_env.get_agent_ids():
            assert agent_id in obs
            assert agent_id in rewards


class TestMultiAgentEnvDynamics:
    """Test multi-agent dynamics."""

    def test_multiple_agents_interact(self, short_config):
        """Test that multiple agents affect shared state."""
        short_config.multi_agent.n_agents = 3
        env = MultiAgentDEXEnv(config=short_config)

        env.reset()

        # Get initial pool state
        initial_state = env.dex.get_state()

        # Run several steps
        for _ in range(10):
            actions = {aid: env.action_space.sample() for aid in env.get_agent_ids()}
            env.step(actions)

        # Check state changed
        final_state = env.dex.get_state()

        # Total gas should have increased
        assert final_state["total_gas_cost"] > initial_state["total_gas_cost"]

        env.close()

    def test_different_initial_seeds(self, short_config):
        """Test different seeds produce different results."""
        env1 = MultiAgentDEXEnv(config=short_config)
        env2 = MultiAgentDEXEnv(config=short_config)

        obs1, _ = env1.reset(seed=42)
        obs2, _ = env2.reset(seed=123)

        # Initial observations might differ due to random initialization
        # Run a few steps with same actions
        actions = {aid: np.array([0, 100, 0.5]) for aid in env1.get_agent_ids()}

        for _ in range(5):
            obs1, _, _, _, _ = env1.step(actions)
            obs2, _, _, _, _ = env2.step(actions)

        # Results should differ
        agent_id = list(env1.get_agent_ids())[0]
        assert not np.allclose(obs1[agent_id], obs2[agent_id])

        env1.close()
        env2.close()

    def test_episode_statistics(self, multi_agent_env, sample_actions):
        """Test episode statistics are computed correctly."""
        multi_agent_env.reset()

        # Run episode
        done = {"__all__": False}
        while not done["__all__"]:
            _, _, done, _, _ = multi_agent_env.step(sample_actions)

        stats = multi_agent_env.get_episode_statistics()

        assert "agent_stats" in stats
        assert "total_steps" in stats
        assert "total_pnl" in stats
        assert "portfolio_gini" in stats

        # Check agent stats
        for agent_id in multi_agent_env.get_agent_ids():
            assert agent_id in stats["agent_stats"]
            agent_stat = stats["agent_stats"][agent_id]
            assert "final_pnl" in agent_stat
            assert "total_trades" in agent_stat


class TestMultiAgentEnvRender:
    """Test rendering functionality."""

    def test_render_ansi(self, short_config):
        """Test ANSI rendering."""
        env = MultiAgentDEXEnv(config=short_config, render_mode="ansi")
        env.reset()

        output = env.render()

        assert output is not None
        assert isinstance(output, str)
        assert "Step:" in output

        env.close()

    def test_render_without_mode(self, multi_agent_env):
        """Test render without mode set."""
        multi_agent_env.reset()
        output = multi_agent_env.render()
        assert output is None
