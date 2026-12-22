"""Contracts for the separate Goose server runtime and unattended inference."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol
from urllib.parse import urlsplit


@dataclass(frozen=True)
class SchedulerEndpoint:
    url: str
    secret: str = field(repr=False)

    def __post_init__(self):
        address = urlsplit(self.url)
        if (address.scheme not in ("http", "https") or not address.port
                or address.netloc != f"127.0.0.1:{address.port}" or address.path
                or address.query or address.fragment or not self.secret):
            raise ValueError("Goose scheduler requires an authenticated IPv4 loopback address.")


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
    """Stage 11 implements this for pinned Goose serve, independently of ACP stdio."""

    def prepare(self) -> None: ...
    def activate(self) -> None: ...
    def snapshot(self) -> dict: ...
    def resume_after_drain(self) -> None: ...
    def start(self) -> None: ...
    def health(self) -> bool: ...
    def drain(self) -> bool: ...
    def stop(self) -> bool: ...
    def restart(self) -> bool: ...
