#!/usr/bin/env python3
"""
Multi-Agent DEX Arbitrage - CLI Entry Point.

Usage:
    python run.py train --n-agents 3 --timesteps 1000000
    python run.py evaluate --model results/trained_models/final
    python run.py demo
    python run.py baselines --episodes 50
    python run.py analyze --nash-equilibrium
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))


def train(args):
    """Train multi-agent system."""
    from src.config import Config
    from src.agents.rl_trainer import MultiAgentDEXTrainer

    print("\n" + "=" * 60)
    print("Multi-Agent DEX Arbitrage Training")
    print("=" * 60)

    # Create config
    config = Config()
    config.multi_agent.n_agents = args.n_agents
    config.rllib.total_timesteps = args.timesteps
    config.rllib.num_workers = args.workers
    config.rllib.policy_type = args.policy_type
    config.seed = args.seed

    # Create trainer
    trainer = MultiAgentDEXTrainer(
        config=config,
        experiment_name=args.name or f"train_{args.n_agents}agents",
    )

    # Train
    results = trainer.train(
        total_timesteps=args.timesteps,
        checkpoint_freq=args.checkpoint_freq,
        verbose=True,
    )

    print("\nTraining completed!")
    print(f"Final model saved to: results/trained_models/{args.name or 'train'}/final")

    trainer.close()


def evaluate(args):
    """Evaluate trained model."""
    from src.config import Config
    from src.agents.rl_trainer import MultiAgentDEXTrainer

    print("\n" + "=" * 60)
    print("Evaluating Trained Model")
    print("=" * 60)

    config = Config()
    config.multi_agent.n_agents = args.n_agents

    trainer = MultiAgentDEXTrainer(config=config)
    trainer.load(args.model)

    results = trainer.evaluate(
        n_episodes=args.episodes,
        deterministic=not args.stochastic,
    )

    print("\nEvaluation Results:")
    print("-" * 40)

    for agent_id, metrics in results["agent_results"].items():
        print(f"\n{agent_id}:")
        print(f"  Mean PnL: ${metrics['mean_pnl']:.2f} (+/- {metrics['std_pnl']:.2f})")
        print(f"  Win Rate: {metrics['win_rate']:.1%}")
        print(f"  Mean Trades: {metrics['mean_trades']:.1f}")

    print(f"\nOverall:")
    overall = results["overall"]
    print(f"  Total Mean PnL: ${overall['total_mean_pnl']:.2f}")
    print(f"  Mean Gini: {overall['mean_gini']:.3f}")

    trainer.close()


def demo(args):
    """Run demo visualization."""
    from src.config import Config
    from src.env.multi_agent_dex_env import MultiAgentDEXEnv
    import numpy as np

    print("\n" + "=" * 60)
    print("Multi-Agent DEX Arbitrage Demo")
    print("=" * 60)

    config = Config()
    config.multi_agent.n_agents = args.n_agents
    config.multi_agent.episode_length = args.steps

    env = MultiAgentDEXEnv(config=config, render_mode="ansi")

    obs, info = env.reset()
    done = {"__all__": False}
    step = 0

    print(f"\nRunning demo with {args.n_agents} agents for {args.steps} steps...")
    print("-" * 40)

    while not done["__all__"]:
        # Random actions
        actions = {
            agent_id: env.action_space.sample()
            for agent_id in env.get_agent_ids()
        }

        obs, rewards, terminateds, truncateds, infos = env.step(actions)
        done = terminateds

        if args.verbose or step % 20 == 0:
            output = env.render()
            if output:
                print(output)

        step += 1

    # Final statistics
    stats = env.get_episode_statistics()
    print("\n" + "=" * 60)
    print("Episode Statistics")
    print("=" * 60)

    for agent_id, agent_stats in stats["agent_stats"].items():
        print(f"\n{agent_id}:")
        print(f"  Final PnL: ${agent_stats['final_pnl']:.2f}")
        print(f"  Total Trades: {agent_stats['total_trades']}")

    print(f"\nAggregate:")
    print(f"  Total PnL: ${stats['total_pnl']:.2f}")
    print(f"  Portfolio Gini: {stats['portfolio_gini']:.3f}")

    env.close()


def baselines(args):
    """Run baseline evaluations."""
    from src.agents.independent_agent import run_baseline_evaluation
    from src.config import Config

    print("\n" + "=" * 60)
    print("Baseline Evaluation")
    print("=" * 60)

    config = Config()
    config.multi_agent.n_agents = args.n_agents

    results = {}

    for agent_type in ["random", "greedy", "conservative"]:
        print(f"\nEvaluating {agent_type} baseline...")
        result = run_baseline_evaluation(
            config=config,
            n_episodes=args.episodes,
            agent_type=agent_type,
        )
        results[agent_type] = result

    print("\n" + "=" * 60)
    print("Baseline Results Summary")
    print("=" * 60)
    print(f"\n{'Agent Type':<15} {'Mean PnL':>12} {'Win Rate':>10} {'Std PnL':>12}")
    print("-" * 50)

    for agent_type, result in results.items():
        print(
            f"{agent_type:<15} "
            f"${result['mean_pnl']:>10.2f} "
            f"{result['win_rate']:>9.1%} "
            f"${result['std_pnl']:>10.2f}"
        )


def analyze(args):
    """Run analysis on trained model."""
    from src.config import Config
    from src.env.multi_agent_dex_env import MultiAgentDEXEnv
    from src.analysis.equilibrium_analyzer import EquilibriumAnalyzer
    from src.analysis.emergent_behavior import EmergentBehaviorAnalyzer

    print("\n" + "=" * 60)
    print("Multi-Agent Analysis")
    print("=" * 60)

    config = Config()
    config.multi_agent.n_agents = args.n_agents

    env = MultiAgentDEXEnv(config=config)

    if args.equilibrium:
        print("\nRunning Nash Equilibrium Analysis...")
        print("-" * 40)

        analyzer = EquilibriumAnalyzer(config)
        # Run with random policies for demonstration
        policies = {aid: None for aid in env.get_agent_ids()}
        result = analyzer.check_nash_equilibrium(env, policies)

        print(f"Is Nash Equilibrium: {result.is_nash_equilibrium}")
        print(f"Epsilon (max improvement): {result.epsilon:.4f}")

        for agent_id, agent_result in result.agent_results.items():
            print(f"\n  {agent_id}:")
            print(f"    Current Payoff: {agent_result.current_payoff:.4f}")
            print(f"    Best Response: {agent_result.best_response_payoff:.4f}")
            print(f"    Is Best Response: {agent_result.is_best_response}")

    if args.behavior:
        print("\nRunning Emergent Behavior Analysis...")
        print("-" * 40)

        behavior_analyzer = EmergentBehaviorAnalyzer(config)

        # Run episodes to collect data
        for _ in range(args.episodes):
            obs, _ = env.reset()
            done = {"__all__": False}

            while not done["__all__"]:
                actions = {aid: env.action_space.sample() for aid in env.get_agent_ids()}
                obs, rewards, terminateds, _, _ = env.step(actions)

                behavior_analyzer.record_step(
                    actions=actions,
                    rewards=rewards,
                    execution_order=list(actions.keys()),
                    step=env.current_step,
                )

                done = terminateds

        summary = behavior_analyzer.get_summary()

        print(f"\nDominant Pattern: {summary['dominant_pattern']}")
        print(f"Confidence: {summary['dominant_confidence']:.2f}")

        print("\nAll Patterns:")
        for pattern in summary["all_patterns"]:
            print(f"  {pattern['pattern']}: {pattern['confidence']:.2f}")

        print("\nAgent Profiles:")
        for agent_id, profile in summary.get("agent_profiles", {}).items():
            print(f"  {agent_id}: {profile.get('strategy', 'unknown')} strategy")

    env.close()


def robustness(args):
    """Run robustness tests."""
    from src.config import Config
    from src.env.multi_agent_dex_env import MultiAgentDEXEnv
    from src.dex.simulator import ShockType

    print("\n" + "=" * 60)
    print(f"Robustness Test: {args.scenario}")
    print("=" * 60)

    config = Config()
    env = MultiAgentDEXEnv(config=config)

    obs, _ = env.reset()

    # Run for some steps
    for _ in range(50):
        actions = {aid: env.action_space.sample() for aid in env.get_agent_ids()}
        env.step(actions)

    # Inject shock
    shock_map = {
        "liquidity_spike": ShockType.LIQUIDITY_SPIKE,
        "pool_collapse": ShockType.POOL_COLLAPSE,
        "price_jump": ShockType.PRICE_JUMP,
        "congestion": ShockType.NETWORK_CONGESTION,
    }

    shock_type = shock_map.get(args.scenario, ShockType.LIQUIDITY_SPIKE)
    result = env.dex.inject_shock(shock_type)
    print(f"\nShock injected: {result}")

    # Continue running
    pre_shock_step = env.current_step
    done = {"__all__": False}

    while not done["__all__"]:
        actions = {aid: env.action_space.sample() for aid in env.get_agent_ids()}
        obs, rewards, terminateds, _, infos = env.step(actions)
        done = terminateds

    # Results
    stats = env.get_episode_statistics()
    print(f"\nPost-shock Results (steps {pre_shock_step} to {stats['total_steps']}):")
    print(f"  Total PnL: ${stats['total_pnl']:.2f}")
    print(f"  Portfolio Gini: {stats['portfolio_gini']:.3f}")

    env.close()


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Multi-Agent DEX Arbitrage System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py train --n-agents 3 --timesteps 100000
  python run.py evaluate --model results/trained_models/final
  python run.py demo --n-agents 5 --steps 100
  python run.py baselines --episodes 50
  python run.py analyze --equilibrium --behavior
  python run.py robustness --scenario liquidity_spike
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Train command
    train_parser = subparsers.add_parser("train", help="Train multi-agent system")
    train_parser.add_argument("--n-agents", type=int, default=3, help="Number of agents")
    train_parser.add_argument("--timesteps", type=int, default=500_000, help="Training timesteps")
    train_parser.add_argument("--workers", type=int, default=4, help="Number of workers")
    train_parser.add_argument("--policy-type", choices=["per_agent", "shared", "grouped"], default="per_agent")
    train_parser.add_argument("--seed", type=int, default=42, help="Random seed")
    train_parser.add_argument("--name", type=str, help="Experiment name")
    train_parser.add_argument("--checkpoint-freq", type=int, default=50, help="Checkpoint frequency")

    # Evaluate command
    eval_parser = subparsers.add_parser("evaluate", help="Evaluate trained model")
    eval_parser.add_argument("--model", type=str, required=True, help="Path to model checkpoint")
    eval_parser.add_argument("--n-agents", type=int, default=3, help="Number of agents")
    eval_parser.add_argument("--episodes", type=int, default=50, help="Number of episodes")
    eval_parser.add_argument("--stochastic", action="store_true", help="Use stochastic actions")

    # Demo command
    demo_parser = subparsers.add_parser("demo", help="Run demo visualization")
    demo_parser.add_argument("--n-agents", type=int, default=3, help="Number of agents")
    demo_parser.add_argument("--steps", type=int, default=100, help="Number of steps")
    demo_parser.add_argument("--verbose", action="store_true", help="Verbose output")

    # Baselines command
    baseline_parser = subparsers.add_parser("baselines", help="Run baseline evaluations")
    baseline_parser.add_argument("--n-agents", type=int, default=3, help="Number of agents")
    baseline_parser.add_argument("--episodes", type=int, default=50, help="Number of episodes")

    # Analyze command
    analyze_parser = subparsers.add_parser("analyze", help="Run analysis")
    analyze_parser.add_argument("--n-agents", type=int, default=3, help="Number of agents")
    analyze_parser.add_argument("--episodes", type=int, default=20, help="Episodes for analysis")
    analyze_parser.add_argument("--equilibrium", action="store_true", help="Run Nash equilibrium analysis")
    analyze_parser.add_argument("--behavior", action="store_true", help="Run behavior analysis")

    # Robustness command
    robust_parser = subparsers.add_parser("robustness", help="Run robustness tests")
    robust_parser.add_argument(
        "--scenario",
        choices=["liquidity_spike", "pool_collapse", "price_jump", "congestion"],
        default="liquidity_spike",
        help="Shock scenario",
    )

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    # Route to appropriate function
    commands = {
        "train": train,
        "evaluate": evaluate,
        "demo": demo,
        "baselines": baselines,
        "analyze": analyze,
        "robustness": robustness,
    }

    try:
        commands[args.command](args)
    except KeyboardInterrupt:
        print("\n\nInterrupted by user.")
        sys.exit(0)
    except Exception as e:
        print(f"\nError: {e}")
        raise


if __name__ == "__main__":
    main()
