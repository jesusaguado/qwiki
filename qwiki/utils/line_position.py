"""Utility for converting character indices to line numbers in text files."""
from pathlib import Path


def char_index_to_line_number(file_path: Path, char_index: int) -> int:
    """Convert a character index to a line number (1-indexed).

    Args:
        file_path: Path to the text file
        char_index: Character position in the file (0-indexed)

    Returns:
        Line number (1-indexed) where the character index is located

    Raises:
        FileNotFoundError: If the file doesn't exist
        ValueError: If char_index is negative
    """
    if char_index < 0:
        raise ValueError(f"char_index must be non-negative, got {char_index}")

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    # Read file and count newlines up to char_index
    line_number = 1
    chars_read = 0

    with open(file_path, 'r', encoding='utf-8') as f:
        while chars_read < char_index:
            char = f.read(1)
            if not char:  # EOF reached before char_index
                break
            if char == '\n':
                line_number += 1
            chars_read += 1

    return line_number
