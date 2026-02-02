"""
Logging utilities for multi-agent DEX arbitrage.

Provides integration with TensorBoard and Weights & Biases.
"""

from typing import Dict, Optional, Any, List
from pathlib import Path
import json
import time
from datetime import datetime

try:
    from torch.utils.tensorboard import SummaryWriter

    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False
    SummaryWriter = None

try:
    import wandb

    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    wandb = None


class ExperimentLogger:
    """
    Unified logging for experiments.

    Supports:
    - TensorBoard
    - Weights & Biases
    - JSON file logging
    """

    def __init__(
        self,
        experiment_name: str,
        log_dir: str = "./results/logs",
        use_tensorboard: bool = True,
        use_wandb: bool = False,
        wandb_project: Optional[str] = None,
        config: Optional[Dict] = None,
    ):
        """
        Initialize logger.

        Args:
            experiment_name: Name of experiment
            log_dir: Directory for logs
            use_tensorboard: Enable TensorBoard
            use_wandb: Enable Weights & Biases
            wandb_project: W&B project name
            config: Configuration to log
        """
        self.experiment_name = experiment_name
        self.log_dir = Path(log_dir) / experiment_name
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.use_tensorboard = use_tensorboard and TENSORBOARD_AVAILABLE
        self.use_wandb = use_wandb and WANDB_AVAILABLE

        self.step = 0
        self.start_time = time.time()

        # TensorBoard
        self.tb_writer = None
        if self.use_tensorboard:
            tb_dir = self.log_dir / "tensorboard"
            tb_dir.mkdir(exist_ok=True)
            self.tb_writer = SummaryWriter(str(tb_dir))

        # W&B
        self.wandb_run = None
        if self.use_wandb:
            self.wandb_run = wandb.init(
                project=wandb_project or "multi-agent-dex-arb",
                name=experiment_name,
                config=config,
            )

        # JSON logging
        self.json_log_path = self.log_dir / "metrics.jsonl"
        self.json_logs: List[Dict] = []

        # Log config
        if config:
            self.log_config(config)

    def log_config(self, config: Dict) -> None:
        """Log configuration."""
        config_path = self.log_dir / "config.json"
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2, default=str)

        if self.use_wandb and self.wandb_run:
            wandb.config.update(config)

    def log_scalar(
        self,
        tag: str,
        value: float,
        step: Optional[int] = None,
    ) -> None:
        """
        Log a scalar value.

        Args:
            tag: Metric name
            value: Metric value
            step: Step number (default: auto-increment)
        """
        if step is None:
            step = self.step

        # TensorBoard
        if self.tb_writer:
            self.tb_writer.add_scalar(tag, value, step)

        # W&B
        if self.use_wandb and self.wandb_run:
            wandb.log({tag: value}, step=step)

        # JSON
        self.json_logs.append({
            "step": step,
            "tag": tag,
            "value": value,
            "timestamp": time.time(),
        })

    def log_scalars(
        self,
        main_tag: str,
        tag_scalar_dict: Dict[str, float],
        step: Optional[int] = None,
    ) -> None:
        """
        Log multiple scalars.

        Args:
            main_tag: Main category
            tag_scalar_dict: {sub_tag: value}
            step: Step number
        """
        if step is None:
            step = self.step

        # TensorBoard
        if self.tb_writer:
            self.tb_writer.add_scalars(main_tag, tag_scalar_dict, step)

        # W&B
        if self.use_wandb and self.wandb_run:
            wandb.log({f"{main_tag}/{k}": v for k, v in tag_scalar_dict.items()}, step=step)

        # JSON
        for tag, value in tag_scalar_dict.items():
            self.json_logs.append({
                "step": step,
                "tag": f"{main_tag}/{tag}",
                "value": value,
                "timestamp": time.time(),
            })

    def log_histogram(
        self,
        tag: str,
        values: Any,
        step: Optional[int] = None,
    ) -> None:
        """
        Log histogram.

        Args:
            tag: Metric name
            values: Array of values
            step: Step number
        """
        if step is None:
            step = self.step

        if self.tb_writer:
            import numpy as np
            self.tb_writer.add_histogram(tag, np.array(values), step)

        if self.use_wandb and self.wandb_run:
            wandb.log({tag: wandb.Histogram(values)}, step=step)

    def log_training_iteration(
        self,
        iteration: int,
        result: Dict[str, Any],
    ) -> None:
        """
        Log a training iteration from RLlib.

        Args:
            iteration: Iteration number
            result: RLlib training result
        """
        step = result.get("timesteps_total", iteration)

        # Log main metrics
        self.log_scalar("training/episode_reward_mean", result.get("episode_reward_mean", 0), step)
        self.log_scalar("training/episode_reward_min", result.get("episode_reward_min", 0), step)
        self.log_scalar("training/episode_reward_max", result.get("episode_reward_max", 0), step)
        self.log_scalar("training/episode_len_mean", result.get("episode_len_mean", 0), step)

        # Log per-policy metrics
        for policy_id, reward in result.get("policy_reward_mean", {}).items():
            self.log_scalar(f"policy/{policy_id}/reward_mean", reward, step)

        # Log custom metrics
        custom_metrics = result.get("custom_metrics", {})
        for key, value in custom_metrics.items():
            if isinstance(value, (int, float)):
                self.log_scalar(f"custom/{key}", value, step)

        # Log timing
        self.log_scalar("timing/total_time_s", time.time() - self.start_time, step)

        self.step = step

    def log_evaluation(
        self,
        eval_results: Dict[str, Any],
        step: Optional[int] = None,
    ) -> None:
        """
        Log evaluation results.

        Args:
            eval_results: Evaluation results
            step: Step number
        """
        if step is None:
            step = self.step

        # Log per-agent metrics
        for agent_id, metrics in eval_results.get("agent_results", {}).items():
            for metric_name, value in metrics.items():
                if isinstance(value, (int, float)):
                    self.log_scalar(f"eval/{agent_id}/{metric_name}", value, step)

        # Log overall metrics
        overall = eval_results.get("overall", {})
        for metric_name, value in overall.items():
            if isinstance(value, (int, float)):
                self.log_scalar(f"eval/overall/{metric_name}", value, step)

    def log_behavior_analysis(
        self,
        analysis: Dict[str, Any],
        step: Optional[int] = None,
    ) -> None:
        """
        Log behavior analysis results.

        Args:
            analysis: Behavior analysis results
            step: Step number
        """
        if step is None:
            step = self.step

        # Log pattern confidences
        for pattern in analysis.get("all_patterns", []):
            self.log_scalar(
                f"behavior/{pattern['pattern']}_confidence",
                pattern["confidence"],
                step,
            )

        # Log dominant pattern
        self.log_scalar(
            "behavior/dominant_confidence",
            analysis.get("dominant_confidence", 0),
            step,
        )

    def log_text(self, tag: str, text: str, step: Optional[int] = None) -> None:
        """Log text."""
        if step is None:
            step = self.step

        if self.tb_writer:
            self.tb_writer.add_text(tag, text, step)

    def increment_step(self) -> int:
        """Increment step counter."""
        self.step += 1
        return self.step

    def flush(self) -> None:
        """Flush all loggers."""
        if self.tb_writer:
            self.tb_writer.flush()

        # Save JSON logs
        with open(self.json_log_path, "a") as f:
            for log in self.json_logs:
                f.write(json.dumps(log) + "\n")
        self.json_logs = []

    def close(self) -> None:
        """Close all loggers."""
        self.flush()

        if self.tb_writer:
            self.tb_writer.close()

        if self.use_wandb and self.wandb_run:
            wandb.finish()


class SimpleLogger:
    """Simple console logger with formatting."""

    def __init__(self, name: str = "DEX-ARB"):
        self.name = name
        self.start_time = time.time()

    def info(self, message: str) -> None:
        """Log info message."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(f"[{timestamp}] [{self.name}] INFO: {message}")

    def warning(self, message: str) -> None:
        """Log warning message."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(f"[{timestamp}] [{self.name}] WARNING: {message}")

    def error(self, message: str) -> None:
        """Log error message."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(f"[{timestamp}] [{self.name}] ERROR: {message}")

    def progress(self, current: int, total: int, prefix: str = "") -> None:
        """Log progress."""
        pct = current / total * 100 if total > 0 else 0
        elapsed = time.time() - self.start_time
        eta = (elapsed / current * (total - current)) if current > 0 else 0

        print(
            f"\r{prefix}Progress: {current}/{total} ({pct:.1f}%) | "
            f"Elapsed: {elapsed:.0f}s | ETA: {eta:.0f}s",
            end="",
        )
        if current >= total:
            print()  # New line at end

    def separator(self, char: str = "=", length: int = 60) -> None:
        """Print separator line."""
        print(char * length)

    def header(self, title: str) -> None:
        """Print header."""
        self.separator()
        print(f" {title}")
        self.separator()


def create_logger(
    experiment_name: str,
    log_dir: str = "./results/logs",
    use_tensorboard: bool = True,
    use_wandb: bool = False,
    config: Optional[Dict] = None,
) -> ExperimentLogger:
    """
    Factory function for creating experiment logger.

    Args:
        experiment_name: Name of experiment
        log_dir: Log directory
        use_tensorboard: Enable TensorBoard
        use_wandb: Enable W&B
        config: Configuration

    Returns:
        ExperimentLogger instance
    """
    return ExperimentLogger(
        experiment_name=experiment_name,
        log_dir=log_dir,
        use_tensorboard=use_tensorboard,
        use_wandb=use_wandb,
        config=config,
    )
