"""
Emergent behavior analysis for multi-agent systems.

Detects patterns like:
- Front-running
- Cooperation/collusion
- Herding behavior
- Strategy specialization
"""

from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum
import numpy as np
from scipy import stats
from collections import defaultdict

from ..config import Config


class BehaviorPattern(Enum):
    """Types of emergent behaviors."""

    FRONT_RUNNING = "front_running"
    COOPERATION = "cooperation"
    HERDING = "herding"
    SPECIALIZATION = "specialization"
    COMPETITION = "competition"
    RANDOM = "random"


@dataclass
class BehaviorDetectionResult:
    """Result of behavior pattern detection."""

    pattern: BehaviorPattern
    confidence: float  # 0-1
    evidence: Dict[str, Any] = field(default_factory=dict)
    agents_involved: List[str] = field(default_factory=list)


@dataclass
class AgentBehaviorProfile:
    """Behavioral profile of a single agent."""

    agent_id: str
    aggression_score: float  # How aggressive in taking opportunities
    timing_score: float  # Early vs late mover
    path_diversity: float  # How diverse are path selections
    success_rate: float
    cooperation_tendency: float
    dominant_strategy: str = "unknown"


class EmergentBehaviorAnalyzer:
    """
    Analyze emergent behaviors in multi-agent systems.

    Tracks:
    - Action timing patterns
    - Path selection correlations
    - Success/failure patterns
    - Agent interactions
    """

    def __init__(self, config: Optional[Config] = None):
        """
        Initialize analyzer.

        Args:
            config: Configuration
        """
        self.config = config or Config()

        # History tracking
        self.action_history: Dict[str, List[Dict]] = defaultdict(list)
        self.reward_history: Dict[str, List[float]] = defaultdict(list)
        self.path_selection_history: Dict[str, List[int]] = defaultdict(list)
        self.execution_order_history: List[List[str]] = []

        # Derived metrics
        self.agent_profiles: Dict[str, AgentBehaviorProfile] = {}

    def record_step(
        self,
        actions: Dict[str, np.ndarray],
        rewards: Dict[str, float],
        execution_order: List[str],
        step: int,
    ) -> None:
        """
        Record a step for analysis.

        Args:
            actions: {agent_id: action_array}
            rewards: {agent_id: reward}
            execution_order: Order in which agents executed
            step: Step number
        """
        for agent_id, action in actions.items():
            self.action_history[agent_id].append({
                "step": step,
                "action": action.copy() if hasattr(action, "copy") else action,
                "path_idx": int(action[0]) if len(action) > 0 else 0,
                "size": float(action[1]) if len(action) > 1 else 0,
                "urgency": float(action[2]) if len(action) > 2 else 0,
            })

            if agent_id in rewards:
                self.reward_history[agent_id].append(rewards[agent_id])
                self.path_selection_history[agent_id].append(int(action[0]))

        self.execution_order_history.append(execution_order)

    def detect_front_running(
        self,
        window: int = 50,
    ) -> BehaviorDetectionResult:
        """
        Detect front-running behavior.

        Front-running: Agent consistently acts before others and profits.

        Args:
            window: Analysis window size

        Returns:
            Detection result
        """
        if len(self.execution_order_history) < window:
            return BehaviorDetectionResult(
                pattern=BehaviorPattern.FRONT_RUNNING,
                confidence=0.0,
                evidence={"reason": "insufficient_data"},
            )

        recent_orders = self.execution_order_history[-window:]

        # Count how often each agent is first
        first_counts = defaultdict(int)
        for order in recent_orders:
            if order:
                first_counts[order[0]] += 1

        # Calculate rewards when first vs not first
        first_rewards = defaultdict(list)
        not_first_rewards = defaultdict(list)

        for i, order in enumerate(recent_orders):
            if not order:
                continue
            first_agent = order[0]

            for agent_id in order:
                reward_idx = len(self.reward_history[agent_id]) - window + i
                if 0 <= reward_idx < len(self.reward_history[agent_id]):
                    reward = self.reward_history[agent_id][reward_idx]
                    if agent_id == first_agent:
                        first_rewards[agent_id].append(reward)
                    else:
                        not_first_rewards[agent_id].append(reward)

        # Detect front-running: agent is often first AND profits more when first
        front_runners = []
        max_advantage = 0.0

        for agent_id in first_counts.keys():
            first_rate = first_counts[agent_id] / window

            if first_rewards[agent_id] and not_first_rewards[agent_id]:
                avg_first = np.mean(first_rewards[agent_id])
                avg_not_first = np.mean(not_first_rewards[agent_id])
                advantage = avg_first - avg_not_first

                if first_rate > 0.3 and advantage > 0:
                    front_runners.append(agent_id)
                    max_advantage = max(max_advantage, advantage)

        confidence = min(1.0, max_advantage / 10.0) if front_runners else 0.0

        return BehaviorDetectionResult(
            pattern=BehaviorPattern.FRONT_RUNNING,
            confidence=confidence,
            evidence={
                "first_counts": dict(first_counts),
                "advantage": max_advantage,
            },
            agents_involved=front_runners,
        )

    def detect_herding(
        self,
        window: int = 50,
        correlation_threshold: float = 0.7,
    ) -> BehaviorDetectionResult:
        """
        Detect herding behavior.

        Herding: Agents making similar decisions at similar times.

        Args:
            window: Analysis window
            correlation_threshold: Threshold for correlation

        Returns:
            Detection result
        """
        agent_ids = list(self.path_selection_history.keys())

        if len(agent_ids) < 2:
            return BehaviorDetectionResult(
                pattern=BehaviorPattern.HERDING,
                confidence=0.0,
            )

        # Get recent path selections
        path_arrays = {}
        min_len = window

        for agent_id in agent_ids:
            paths = self.path_selection_history[agent_id][-window:]
            if len(paths) < min_len:
                min_len = len(paths)
            path_arrays[agent_id] = paths

        if min_len < 10:
            return BehaviorDetectionResult(
                pattern=BehaviorPattern.HERDING,
                confidence=0.0,
            )

        # Trim to same length
        for agent_id in path_arrays:
            path_arrays[agent_id] = path_arrays[agent_id][-min_len:]

        # Calculate pairwise correlations
        correlations = []
        herding_pairs = []

        for i, aid1 in enumerate(agent_ids):
            for aid2 in agent_ids[i + 1:]:
                arr1 = np.array(path_arrays[aid1])
                arr2 = np.array(path_arrays[aid2])

                if np.std(arr1) > 0 and np.std(arr2) > 0:
                    corr, _ = stats.pearsonr(arr1, arr2)
                    correlations.append(corr)

                    if corr > correlation_threshold:
                        herding_pairs.append((aid1, aid2, corr))

        avg_corr = np.mean(correlations) if correlations else 0
        confidence = min(1.0, avg_corr) if avg_corr > 0 else 0.0

        involved = list(set(a for pair in herding_pairs for a in pair[:2]))

        return BehaviorDetectionResult(
            pattern=BehaviorPattern.HERDING,
            confidence=confidence,
            evidence={
                "average_correlation": avg_corr,
                "herding_pairs": herding_pairs,
            },
            agents_involved=involved,
        )

    def detect_cooperation(
        self,
        window: int = 50,
    ) -> BehaviorDetectionResult:
        """
        Detect cooperation/collusion patterns.

        Cooperation: Agents avoiding competition, taking turns.

        Args:
            window: Analysis window

        Returns:
            Detection result
        """
        agent_ids = list(self.path_selection_history.keys())

        if len(agent_ids) < 2:
            return BehaviorDetectionResult(
                pattern=BehaviorPattern.COOPERATION,
                confidence=0.0,
            )

        # Check for path partitioning (agents using different paths)
        path_usage = {}
        for agent_id in agent_ids:
            paths = self.path_selection_history[agent_id][-window:]
            path_usage[agent_id] = set(paths)

        # Calculate overlap
        total_overlap = 0
        pair_count = 0

        for i, aid1 in enumerate(agent_ids):
            for aid2 in agent_ids[i + 1:]:
                overlap = len(path_usage[aid1] & path_usage[aid2])
                total_paths = len(path_usage[aid1] | path_usage[aid2])
                if total_paths > 0:
                    total_overlap += overlap / total_paths
                    pair_count += 1

        avg_overlap = total_overlap / pair_count if pair_count > 0 else 1.0

        # Low overlap suggests cooperation (path partitioning)
        cooperation_score = 1.0 - avg_overlap

        # Check for turn-taking patterns
        if self.execution_order_history:
            recent_orders = self.execution_order_history[-window:]
            success_patterns = self._analyze_turn_taking(recent_orders)
        else:
            success_patterns = {}

        confidence = cooperation_score * 0.7

        return BehaviorDetectionResult(
            pattern=BehaviorPattern.COOPERATION,
            confidence=confidence,
            evidence={
                "path_overlap": avg_overlap,
                "cooperation_score": cooperation_score,
                "turn_taking": success_patterns,
            },
            agents_involved=agent_ids if cooperation_score > 0.5 else [],
        )

    def _analyze_turn_taking(
        self,
        orders: List[List[str]],
    ) -> Dict[str, float]:
        """Analyze turn-taking patterns in execution order."""
        if len(orders) < 10:
            return {}

        # Check if first position rotates
        first_agents = [o[0] for o in orders if o]
        if not first_agents:
            return {}

        # Calculate entropy of first position distribution
        unique, counts = np.unique(first_agents, return_counts=True)
        probs = counts / counts.sum()
        entropy = -np.sum(probs * np.log(probs + 1e-10))
        max_entropy = np.log(len(unique))

        # High entropy = more rotation = potential turn-taking
        rotation_score = entropy / max_entropy if max_entropy > 0 else 0

        return {
            "rotation_score": rotation_score,
            "first_distribution": dict(zip(unique, counts.tolist())),
        }

    def detect_specialization(
        self,
        window: int = 100,
    ) -> BehaviorDetectionResult:
        """
        Detect strategy specialization.

        Specialization: Agents developing distinct, consistent strategies.

        Args:
            window: Analysis window

        Returns:
            Detection result
        """
        agent_ids = list(self.action_history.keys())

        if not agent_ids:
            return BehaviorDetectionResult(
                pattern=BehaviorPattern.SPECIALIZATION,
                confidence=0.0,
            )

        specializations = {}

        for agent_id in agent_ids:
            actions = self.action_history[agent_id][-window:]

            if len(actions) < 10:
                continue

            # Analyze action distribution
            sizes = [a["size"] for a in actions]
            urgencies = [a["urgency"] for a in actions]
            paths = [a["path_idx"] for a in actions]

            # Classify strategy
            avg_size = np.mean(sizes)
            avg_urgency = np.mean(urgencies)
            path_diversity = len(set(paths)) / max(len(paths), 1)

            if avg_size > 700 and avg_urgency > 0.6:
                strategy = "aggressive"
            elif avg_size < 300 and avg_urgency < 0.4:
                strategy = "conservative"
            elif path_diversity > 0.5:
                strategy = "diversified"
            elif path_diversity < 0.2:
                strategy = "focused"
            else:
                strategy = "balanced"

            specializations[agent_id] = {
                "strategy": strategy,
                "avg_size": avg_size,
                "avg_urgency": avg_urgency,
                "path_diversity": path_diversity,
            }

        # Check if agents have different specializations
        strategies = [s["strategy"] for s in specializations.values()]
        unique_strategies = len(set(strategies))
        diversity = unique_strategies / len(strategies) if strategies else 0

        confidence = diversity

        return BehaviorDetectionResult(
            pattern=BehaviorPattern.SPECIALIZATION,
            confidence=confidence,
            evidence={
                "agent_specializations": specializations,
                "strategy_diversity": diversity,
            },
            agents_involved=agent_ids,
        )

    def build_agent_profiles(self) -> Dict[str, AgentBehaviorProfile]:
        """
        Build behavioral profiles for all agents.

        Returns:
            {agent_id: AgentBehaviorProfile}
        """
        self.agent_profiles = {}

        for agent_id in self.action_history.keys():
            actions = self.action_history[agent_id]
            rewards = self.reward_history[agent_id]

            if not actions:
                continue

            # Calculate metrics
            sizes = [a["size"] for a in actions]
            urgencies = [a["urgency"] for a in actions]
            paths = [a["path_idx"] for a in actions]

            # Aggression: high size + high urgency
            aggression = (np.mean(sizes) / 1000 + np.mean(urgencies)) / 2

            # Timing: based on execution order
            timing_scores = []
            for i, order in enumerate(self.execution_order_history):
                if agent_id in order:
                    position = order.index(agent_id)
                    timing_scores.append(1 - position / len(order))
            timing = np.mean(timing_scores) if timing_scores else 0.5

            # Path diversity
            path_diversity = len(set(paths)) / 10  # Normalized by max paths

            # Success rate
            success_rate = np.mean([r > 0 for r in rewards]) if rewards else 0

            # Cooperation tendency (inverse of aggression when others succeed)
            cooperation = 1 - aggression

            # Dominant strategy
            if aggression > 0.7:
                strategy = "aggressive"
            elif aggression < 0.3:
                strategy = "conservative"
            elif path_diversity > 0.5:
                strategy = "diversified"
            else:
                strategy = "balanced"

            self.agent_profiles[agent_id] = AgentBehaviorProfile(
                agent_id=agent_id,
                aggression_score=aggression,
                timing_score=timing,
                path_diversity=path_diversity,
                success_rate=success_rate,
                cooperation_tendency=cooperation,
                dominant_strategy=strategy,
            )

        return self.agent_profiles

    def detect_all_patterns(
        self,
        window: int = 50,
    ) -> List[BehaviorDetectionResult]:
        """
        Run all pattern detection algorithms.

        Args:
            window: Analysis window

        Returns:
            List of detection results
        """
        return [
            self.detect_front_running(window),
            self.detect_herding(window),
            self.detect_cooperation(window),
            self.detect_specialization(window),
        ]

    def get_summary(self) -> Dict[str, Any]:
        """Get summary of all analyses."""
        patterns = self.detect_all_patterns()
        profiles = self.build_agent_profiles()

        dominant_pattern = max(patterns, key=lambda p: p.confidence)

        return {
            "dominant_pattern": dominant_pattern.pattern.value,
            "dominant_confidence": dominant_pattern.confidence,
            "all_patterns": [
                {"pattern": p.pattern.value, "confidence": p.confidence}
                for p in patterns
            ],
            "agent_profiles": {
                aid: {
                    "strategy": p.dominant_strategy,
                    "aggression": p.aggression_score,
                    "success_rate": p.success_rate,
                }
                for aid, p in profiles.items()
            },
            "total_steps_analyzed": len(self.execution_order_history),
        }

    def reset(self) -> None:
        """Reset analyzer state."""
        self.action_history.clear()
        self.reward_history.clear()
        self.path_selection_history.clear()
        self.execution_order_history.clear()
        self.agent_profiles.clear()
