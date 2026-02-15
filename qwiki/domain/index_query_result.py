from pathlib import Path
from dataclasses import dataclass


@dataclass
class IndexQueryResult:
    filepath: Path
    filename: str
    score: float
    node_id: str  # ID of the highest scoring node/chunk
    line_position: int  # Line number where the highest scoring chunk starts (1-indexed)
