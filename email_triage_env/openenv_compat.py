from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Generic, TypeVar

try:
    from core.env_server import Action, Environment, Observation, State, create_fastapi_app  # type: ignore[import-not-found]
    from core.http_env_client import HTTPEnvClient  # type: ignore[import-not-found]
    from core.types import StepResult  # type: ignore[import-not-found]
except ImportError:
    try:
        from fastapi import FastAPI
    except ImportError:  # pragma: no cover - fallback for baseline-only runs
        FastAPI = None  # type: ignore[assignment]

    @dataclass
    class Action:
        metadata: dict[str, Any] = field(default_factory=dict)

    @dataclass
    class Observation:
        done: bool = False
        reward: float | None = 0.0
        metadata: dict[str, Any] = field(default_factory=dict)

    @dataclass
    class State:
        episode_id: str | None = None

    @dataclass
    class StepResult:
        observation: Observation
        reward: float | None = 0.0
        done: bool = False

    class Environment(ABC):
        @abstractmethod
        def reset(self) -> Observation:
            raise NotImplementedError

        @abstractmethod
        def step(self, action: Action) -> Observation:
            raise NotImplementedError

        @property
        @abstractmethod
        def state(self) -> State:
            raise NotImplementedError

    A = TypeVar("A", bound=Action)
    O = TypeVar("O", bound=Observation)

    class HTTPEnvClient(Generic[A, O]):
        def __init__(self, base_url: str = "http://localhost:8000"):
            self.base_url = base_url

        def reset(self) -> StepResult:
            raise RuntimeError("HTTPEnvClient fallback cannot execute network calls")

        def step(self, action: A) -> StepResult:
            raise RuntimeError("HTTPEnvClient fallback cannot execute network calls")

        def state(self) -> State:
            raise RuntimeError("HTTPEnvClient fallback cannot execute network calls")

    def create_fastapi_app(env: Environment):
        if FastAPI is None:
            raise RuntimeError("fastapi is required to run the server. Install dependencies with: pip install -e .")
        app = FastAPI(title="Email Triage OpenEnv Fallback Server")

        @app.get("/health")
        def health() -> dict[str, str]:
            return {"status": "healthy"}

        @app.post("/reset")
        def reset() -> dict[str, Any]:
            obs = env.reset()
            return asdict(obs)

        @app.post("/step")
        def step(action: dict[str, Any]) -> dict[str, Any]:
            obs = env.step(action=action)  # type: ignore[arg-type]
            return asdict(obs)

        @app.get("/state")
        def state() -> dict[str, Any]:
            return asdict(env.state)

        return app
