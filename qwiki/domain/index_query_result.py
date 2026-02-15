from pathlib import Path
from dataclasses import dataclass


@dataclass
class IndexQueryResult:
    filepath: Path
    filename: str
    score: float
