from dataclasses import dataclass


@dataclass
class RefreshResult:
    refreshed: int
    deleted: int
    new: int
    skipped: int
