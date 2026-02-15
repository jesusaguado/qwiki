from dataclasses import dataclass


@dataclass
class RefreshResult:
    refreshed: int = 0
    deleted: int = 0
    new: int = 0
    skipped: int = 0
