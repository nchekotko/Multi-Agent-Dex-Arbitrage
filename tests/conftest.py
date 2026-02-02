"""
Pytest fixtures for multi-agent DEX arbitrage tests.
"""

import pytest
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from src.config import Config
from src.dex.simulator import DEXSimulator
from src.dex.path_finder import ArbitragePathFinder
from src.env.multi_agent_dex_env import MultiAgentDEXEnv


@pytest.fixture
def config():
    """Default configuration."""
    return Config()


@pytest.fixture
def short_config():
    """Short episode configuration for faster tests."""
    config = Config()
    config.multi_agent.episode_length = 20
    config.multi_agent.n_agents = 2
    config.rllib.total_timesteps = 1000
    return config


@pytest.fixture
def dex_simulator(config):
    """DEX simulator instance."""
    return DEXSimulator(config.dex, seed=42)


@pytest.fixture
def path_finder(dex_simulator, config):
    """Arbitrage path finder instance."""
    return ArbitragePathFinder(dex_simulator, config)


@pytest.fixture
def multi_agent_env(short_config):
    """Multi-agent environment instance."""
    env = MultiAgentDEXEnv(config=short_config)
    yield env
    env.close()


@pytest.fixture
def sample_actions(multi_agent_env):
    """Sample actions for all agents."""
    return {
        agent_id: multi_agent_env.action_space.sample()
        for agent_id in multi_agent_env.get_agent_ids()
    }
