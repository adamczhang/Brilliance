"""Contracts for native recipe scheduling and unattended inference."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class EngineReadiness:
    generation: int
    model: str
    ready: bool


@dataclass(frozen=True)
class SchedulerPaths:
    root: Path
    workspace: Path
    runtime_owner: Path


class SchedulerRuntime(Protocol):
    """Lifecycle shared by Desktop, tray and updater."""

    def prepare(self) -> None: ...
    def activate(self) -> None: ...
    def snapshot(self) -> dict: ...
    def resume_after_drain(self) -> None: ...
    def start(self) -> None: ...
    def health(self) -> bool: ...
    def drain(self) -> bool: ...
    def stop(self) -> bool: ...
    def restart(self) -> bool: ...
