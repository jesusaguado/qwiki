"""Unit tests for document_hash module."""

import hashlib
import tempfile
from pathlib import Path

import pytest

from src.utils.document_hash import (
    compute_file_hash,
    compute_hashes_for_directory,
    has_file_changed,
)


class TestComputeFileHash:
    """Tests for compute_file_hash function."""

    def test_basic_hash_computation(self, tmp_path):
        """Test basic hash computation with known content."""
        # Create test file with known content
        test_file = tmp_path / "test.md"
        content = b"Hello, World!\n"
        test_file.write_bytes(content)

        # Compute expected hash
        expected_hash = hashlib.sha256(content).hexdigest()

        # Test
        result = compute_file_hash(test_file)
        assert result == expected_hash
        assert len(result) == 64
        assert result.islower()

    def test_hash_is_deterministic(self, tmp_path):
        """Test that same content produces same hash."""
        test_file = tmp_path / "test.md"
        test_file.write_text("Deterministic content")

        hash1 = compute_file_hash(test_file)
        hash2 = compute_file_hash(test_file)

        assert hash1 == hash2

    def test_different_content_different_hash(self, tmp_path):
        """Test that different content produces different hashes."""
        file1 = tmp_path / "file1.md"
        file2 = tmp_path / "file2.md"

        file1.write_text("Content A")
        file2.write_text("Content B")

        hash1 = compute_file_hash(file1)
        hash2 = compute_file_hash(file2)

        assert hash1 != hash2

    def test_empty_file(self, tmp_path):
        """Test that empty file produces valid hash."""
        empty_file = tmp_path / "empty.md"
        empty_file.write_bytes(b"")

        result = compute_file_hash(empty_file)

        # SHA-256 of empty string
        expected = hashlib.sha256(b"").hexdigest()
        assert result == expected
        assert len(result) == 64

    def test_large_file(self, tmp_path):
        """Test hashing large file (>1MB) works efficiently."""
        large_file = tmp_path / "large.md"

        # Create 2MB file
        content = b"X" * (2 * 1024 * 1024)
        large_file.write_bytes(content)

        result = compute_file_hash(large_file)

        expected = hashlib.sha256(content).hexdigest()
        assert result == expected

    def test_nonexistent_file(self, tmp_path):
        """Test that nonexistent file raises FileNotFoundError."""
        nonexistent = tmp_path / "does_not_exist.md"

        with pytest.raises(FileNotFoundError):
            compute_file_hash(nonexistent)

    def test_directory_not_file(self, tmp_path):
        """Test that directory path raises IsADirectoryError."""
        directory = tmp_path / "subdir"
        directory.mkdir()

        with pytest.raises(IsADirectoryError):
            compute_file_hash(directory)

    def test_permission_denied(self, tmp_path):
        """Test handling of permission denied errors."""
        restricted_file = tmp_path / "restricted.md"
        restricted_file.write_text("Secret content")

        # Remove read permissions
        restricted_file.chmod(0o000)

        try:
            with pytest.raises(PermissionError):
                compute_file_hash(restricted_file)
        finally:
            # Restore permissions for cleanup
            restricted_file.chmod(0o644)


class TestComputeHashesForDirectory:
    """Tests for compute_hashes_for_directory function."""

    def test_batch_hash_computation(self, tmp_path):
        """Test computing hashes for multiple files."""
        # Create multiple test files
        files = []
        for i in range(3):
            file_path = tmp_path / f"file{i}.md"
            file_path.write_text(f"Content {i}")
            files.append(file_path)

        results = compute_hashes_for_directory(tmp_path)

        assert len(results) == 3
        for file_path in files:
            assert file_path.absolute() in results
            assert len(results[file_path.absolute()]) == 64

    def test_pattern_filtering(self, tmp_path):
        """Test that only matching files are processed."""
        # Create .md and .txt files
        (tmp_path / "doc1.md").write_text("Markdown 1")
        (tmp_path / "doc2.md").write_text("Markdown 2")
        (tmp_path / "notes.txt").write_text("Text file")

        results = compute_hashes_for_directory(tmp_path, pattern="*.md")

        assert len(results) == 2
        assert all(str(path).endswith(".md") for path in results.keys())

    def test_recursive_search(self, tmp_path):
        """Test recursive directory traversal."""
        # Create nested structure
        (tmp_path / "root.md").write_text("Root")
        subdir = tmp_path / "subdir"
        subdir.mkdir()
        (subdir / "nested.md").write_text("Nested")

        results = compute_hashes_for_directory(tmp_path, recursive=True)

        assert len(results) == 2

    def test_non_recursive_search(self, tmp_path):
        """Test non-recursive directory scan."""
        # Create nested structure
        (tmp_path / "root.md").write_text("Root")
        subdir = tmp_path / "subdir"
        subdir.mkdir()
        (subdir / "nested.md").write_text("Nested")

        results = compute_hashes_for_directory(tmp_path, recursive=False)

        # Should only find root.md
        assert len(results) == 1
        assert any("root.md" in str(path) for path in results.keys())

    def test_empty_directory(self, tmp_path):
        """Test that empty directory returns empty dict."""
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()

        results = compute_hashes_for_directory(empty_dir)

        assert results == {}

    def test_nonexistent_directory(self, tmp_path):
        """Test that nonexistent directory returns empty dict."""
        nonexistent = tmp_path / "does_not_exist"

        results = compute_hashes_for_directory(nonexistent)

        assert results == {}

    def test_partial_results_on_error(self, tmp_path):
        """Test that batch processing continues despite individual file errors."""
        # Create good files
        (tmp_path / "good1.md").write_text("Good 1")
        (tmp_path / "good2.md").write_text("Good 2")

        # Create restricted file
        restricted = tmp_path / "restricted.md"
        restricted.write_text("Restricted")
        restricted.chmod(0o000)

        try:
            results = compute_hashes_for_directory(tmp_path)

            # Should have hashes for the 2 good files
            assert len(results) == 2
            assert any("good1.md" in str(path) for path in results.keys())
            assert any("good2.md" in str(path) for path in results.keys())
        finally:
            # Restore permissions for cleanup
            restricted.chmod(0o644)


class TestHasFileChanged:
    """Tests for has_file_changed function."""

    def test_unchanged_file(self, tmp_path):
        """Test that unchanged file returns False."""
        test_file = tmp_path / "test.md"
        test_file.write_text("Original content")

        original_hash = compute_file_hash(test_file)

        assert has_file_changed(test_file, original_hash) is False

    def test_changed_file(self, tmp_path):
        """Test that changed file returns True."""
        test_file = tmp_path / "test.md"
        test_file.write_text("Original content")

        original_hash = compute_file_hash(test_file)

        # Modify file
        test_file.write_text("Modified content")

        assert has_file_changed(test_file, original_hash) is True

    def test_restored_file(self, tmp_path):
        """Test that file restored to original content has same hash."""
        test_file = tmp_path / "test.md"
        original_content = "Original content"
        test_file.write_text(original_content)

        original_hash = compute_file_hash(test_file)

        # Modify and restore
        test_file.write_text("Temporary modification")
        test_file.write_text(original_content)

        assert has_file_changed(test_file, original_hash) is False

    def test_whitespace_changes_detected(self, tmp_path):
        """Test that whitespace changes are detected."""
        test_file = tmp_path / "test.md"
        test_file.write_text("Line 1\nLine 2")

        original_hash = compute_file_hash(test_file)

        # Add whitespace
        test_file.write_text("Line 1\nLine 2\n")

        assert has_file_changed(test_file, original_hash) is True

    def test_case_changes_detected(self, tmp_path):
        """Test that case changes are detected."""
        test_file = tmp_path / "test.md"
        test_file.write_text("Hello World")

        original_hash = compute_file_hash(test_file)

        # Change case
        test_file.write_text("HELLO WORLD")

        assert has_file_changed(test_file, original_hash) is True


class TestIntegration:
    """Integration tests with realistic scenarios."""

    def test_markdown_file_workflow(self, tmp_path):
        """Test complete workflow with markdown files."""
        # Create initial markdown file
        doc = tmp_path / "document.md"
        doc.write_text("# Title\n\nContent here.")

        # Compute initial hash
        hash1 = compute_file_hash(doc)

        # Verify file hasn't changed
        assert not has_file_changed(doc, hash1)

        # Modify document
        doc.write_text("# Title\n\nUpdated content here.")

        # Verify change detected
        assert has_file_changed(doc, hash1)

        # Compute new hash
        hash2 = compute_file_hash(doc)
        assert hash1 != hash2

        # Verify new hash is stable
        assert not has_file_changed(doc, hash2)

    def test_batch_processing_vimwiki_structure(self, tmp_path):
        """Test batch processing with vimwiki-like structure."""
        # Create vimwiki-like structure
        (tmp_path / "index.md").write_text("# Wiki Index")

        notes = tmp_path / "notes"
        notes.mkdir()
        (notes / "note1.md").write_text("# Note 1")
        (notes / "note2.md").write_text("# Note 2")

        projects = tmp_path / "projects"
        projects.mkdir()
        (projects / "project1.md").write_text("# Project 1")

        # Compute hashes
        hashes = compute_hashes_for_directory(tmp_path)

        # Verify all markdown files found
        assert len(hashes) == 4

        # Verify hashes are unique
        hash_values = list(hashes.values())
        assert len(set(hash_values)) == 4

        # Verify all hashes are valid
        for hash_value in hash_values:
            assert len(hash_value) == 64
            assert hash_value.islower()
