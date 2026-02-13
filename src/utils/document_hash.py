"""Document hash computation utilities.

This module provides functions for computing SHA-256 hashes of files
to detect content changes. Used for minimal reindexing in RAG pipeline.
"""

import hashlib
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def compute_file_hash(file_path: Path) -> str:
    """
    Compute SHA-256 hash of file content.

    Reads file in chunks for memory efficiency, suitable for files of any size.

    Args:
        file_path: Path to the file

    Returns:
        Lowercase hexadecimal string of SHA-256 hash (64 characters)

    Raises:
        FileNotFoundError: If file doesn't exist
        PermissionError: If file can't be read
        IsADirectoryError: If path is a directory, not a file

    Example:
        >>> from pathlib import Path
        >>> hash_value = compute_file_hash(Path("document.md"))
        >>> len(hash_value)
        64
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if file_path.is_dir():
        raise IsADirectoryError(f"Path is a directory, not a file: {file_path}")

    sha256 = hashlib.sha256()

    try:
        with open(file_path, "rb") as f:
            # Read in 8KB chunks for memory efficiency
            while chunk := f.read(8192):
                sha256.update(chunk)
    except PermissionError as e:
        raise PermissionError(f"Permission denied reading file: {file_path}") from e

    return sha256.hexdigest()


def compute_hashes_for_directory(
    directory: Path,
    pattern: str = "*.md",
    recursive: bool = True
) -> dict[Path, str]:
    """
    Compute hashes for all matching files in directory.

    Handles errors gracefully per-file - if one file fails, continues
    processing others and returns partial results.

    Args:
        directory: Root directory to scan
        pattern: Glob pattern for files (default: *.md)
        recursive: If True, search recursively (default); if False, only top level

    Returns:
        Dictionary mapping absolute file paths to their SHA-256 hashes

    Example:
        >>> from pathlib import Path
        >>> hashes = compute_hashes_for_directory(Path("/wiki"))
        >>> len(hashes)
        42
    """
    directory = Path(directory)

    if not directory.exists():
        logger.error(f"Directory not found: {directory}")
        return {}

    if not directory.is_dir():
        logger.error(f"Path is not a directory: {directory}")
        return {}

    # Find all matching files
    if recursive:
        files = directory.rglob(pattern)
    else:
        files = directory.glob(pattern)

    results = {}
    error_count = 0

    for file_path in files:
        try:
            if file_path.is_file():
                hash_value = compute_file_hash(file_path)
                results[file_path.absolute()] = hash_value
        except (FileNotFoundError, PermissionError, IsADirectoryError) as e:
            logger.warning(f"Failed to hash {file_path}: {e}")
            error_count += 1
        except Exception as e:
            logger.error(f"Unexpected error hashing {file_path}: {e}")
            error_count += 1

    logger.info(
        f"Computed hashes for {len(results)} files "
        f"({error_count} errors) in {directory}"
    )

    return results


def has_file_changed(file_path: Path, stored_hash: str) -> bool:
    """
    Check if a file has changed by comparing its current hash to a stored hash.

    Args:
        file_path: Path to the file
        stored_hash: Previously computed SHA-256 hash (64-char hex string)

    Returns:
        True if file has changed or can't be read, False if unchanged

    Raises:
        FileNotFoundError: If file doesn't exist
        PermissionError: If file can't be read

    Example:
        >>> from pathlib import Path
        >>> old_hash = "a7ffc6f8bf1ed76651c14756a061d662f580ff4de43b49fa82d80a4b80f8434a"
        >>> has_file_changed(Path("document.md"), old_hash)
        False
    """
    current_hash = compute_file_hash(file_path)
    return current_hash != stored_hash
