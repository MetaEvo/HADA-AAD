"""Parameter controller interface.

Defines `ParamController` abstract interface that DQN-based controllers should implement.
"""
from abc import ABC, abstractmethod
from typing import Dict, Any


class ParamController(ABC):
    @abstractmethod
    def reset(self, problem_meta: Dict[str, Any]) -> None:
        """Called at the start of optimization for a new problem/run."""

    @abstractmethod
    def step(self, observation: Dict[str, Any]) -> Dict[str, float]:
        """Given an observation, return a dict of DE parameters to use."""