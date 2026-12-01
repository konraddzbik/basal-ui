"""Collaborators shared by UI route groups."""

from dataclasses import dataclass


@dataclass(frozen=True)
class AppContext:
    fleet: object
    settings: object
    stats: object
    hardware_fn: object
    memory_providers: object
