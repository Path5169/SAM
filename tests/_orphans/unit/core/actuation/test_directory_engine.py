"""Tests for DirectoryEngine: directory CRUD and inspection."""

import pytest
from pathlib import Path

from actuation.engines.directory_engine import DirectoryEngine


@pytest.fixture
def engine() -> DirectoryEngine:
    return DirectoryEngine()


@pytest.fixture
def tmp(tmp_path: Path) -> Path:
    return tmp_path


class TestCreateDir:
    def test_creates_new_dir(self, engine, tmp):
        p = tmp / "newdir"
        result = engine.create_dir(str(p))
        assert result.is_dir()

    def test_creates_nested_dirs(self, engine, tmp):
        p = tmp / "a" / "b" / "c"
        engine.create_dir(str(p))
        assert p.is_dir()

    def test_exist_ok_no_error(self, engine, tmp):
        p = tmp / "existing"
        p.mkdir()
        engine.create_dir(str(p), exist_ok=True)  # should not raise

    def test_raises_on_existing_when_not_ok(self, engine, tmp):
        p = tmp / "existing"
        p.mkdir()
        with pytest.raises(FileExistsError):
            engine.create_dir(str(p), exist_ok=False)


class TestMoveDir:
    def test_moves_directory(self, engine, tmp):
        src = tmp / "src_dir"
        src.mkdir()
        (src / "file.txt").write_text("data")
        dst = tmp / "dst_dir"
        result = engine.move_dir(str(src), str(dst))
        assert result.is_dir()
        assert not src.exists()
        assert (result / "file.txt").read_text() == "data"

    def test_raises_on_missing_source(self, engine, tmp):
        with pytest.raises(FileNotFoundError):
            engine.move_dir(str(tmp / "ghost"), str(tmp / "dst"))

    def test_raises_on_existing_destination(self, engine, tmp):
        src = tmp / "src"
        dst = tmp / "dst"
        src.mkdir()
        dst.mkdir()
        with pytest.raises(FileExistsError):
            engine.move_dir(str(src), str(dst))

    def test_raises_when_source_is_file(self, engine, tmp):
        p = tmp / "file.txt"
        p.write_text("x")
        with pytest.raises(NotADirectoryError):
            engine.move_dir(str(p), str(tmp / "dst"))


class TestRenameDir:
    def test_renames_directory(self, engine, tmp):
        src = tmp / "old_name"
        src.mkdir()
        result = engine.rename_dir(str(src), "new_name")
        assert result.is_dir()
        assert result.name == "new_name"
        assert not src.exists()

    def test_raises_on_missing(self, engine, tmp):
        with pytest.raises(FileNotFoundError):
            engine.rename_dir(str(tmp / "ghost"), "new_name")

    def test_raises_if_target_exists(self, engine, tmp):
        src = tmp / "src"
        dst = tmp / "dst"
        src.mkdir()
        dst.mkdir()
        with pytest.raises(FileExistsError):
            engine.rename_dir(str(src), "dst")


class TestRemoveDir:
    def test_removes_empty_dir(self, engine, tmp):
        p = tmp / "empty"
        p.mkdir()
        engine.remove_dir(str(p))
        assert not p.exists()

    def test_raises_on_nonempty_without_recursive(self, engine, tmp):
        p = tmp / "nonempty"
        p.mkdir()
        (p / "file.txt").write_text("x")
        with pytest.raises(OSError):
            engine.remove_dir(str(p), recursive=False)

    def test_recursive_removes_contents(self, engine, tmp):
        p = tmp / "tree"
        (p / "sub").mkdir(parents=True)
        (p / "sub" / "file.txt").write_text("x")
        engine.remove_dir(str(p), recursive=True)
        assert not p.exists()

    def test_raises_on_missing(self, engine, tmp):
        with pytest.raises(FileNotFoundError):
            engine.remove_dir(str(tmp / "ghost"))

    def test_raises_on_file(self, engine, tmp):
        p = tmp / "file.txt"
        p.write_text("x")
        with pytest.raises(NotADirectoryError):
            engine.remove_dir(str(p))


class TestListDir:
    def test_lists_flat_directory(self, engine, tmp):
        (tmp / "a.txt").write_text("a")
        (tmp / "b.txt").write_text("b")
        (tmp / "subdir").mkdir()
        listing = engine.list_dir(str(tmp))
        names = {e.name for e in listing.entries}
        assert "a.txt" in names
        assert "b.txt" in names
        assert "subdir" in names
        assert listing.total_files == 2
        assert listing.total_dirs == 1

    def test_lists_recursively(self, engine, tmp):
        sub = tmp / "sub"
        sub.mkdir()
        (sub / "deep.txt").write_text("x")
        listing = engine.list_dir(str(tmp), recursive=True)
        names = {e.name for e in listing.entries}
        assert "deep.txt" in names

    def test_raises_on_missing_dir(self, engine, tmp):
        with pytest.raises(FileNotFoundError):
            engine.list_dir(str(tmp / "ghost"))

    def test_raises_on_file(self, engine, tmp):
        p = tmp / "file.txt"
        p.write_text("x")
        with pytest.raises(NotADirectoryError):
            engine.list_dir(str(p))

    def test_entries_include_size_for_files(self, engine, tmp):
        p = tmp / "sized.txt"
        p.write_text("hello")
        listing = engine.list_dir(str(tmp))
        sized = next(e for e in listing.entries if e.name == "sized.txt")
        assert sized.size_bytes == 5

    def test_entries_have_none_size_for_dirs(self, engine, tmp):
        sub = tmp / "sub"
        sub.mkdir()
        listing = engine.list_dir(str(tmp))
        subdir_entry = next(e for e in listing.entries if e.name == "sub")
        assert subdir_entry.size_bytes is None


class TestExists:
    def test_exists_true_for_real_dir(self, engine, tmp):
        assert engine.exists(str(tmp)) is True

    def test_exists_false_for_missing(self, engine, tmp):
        assert engine.exists(str(tmp / "ghost")) is False

    def test_exists_false_for_file(self, engine, tmp):
        p = tmp / "file.txt"
        p.write_text("x")
        assert engine.exists(str(p)) is False


class TestSize:
    def test_size_of_directory(self, engine, tmp):
        (tmp / "a.txt").write_bytes(b"x" * 100)
        (tmp / "b.txt").write_bytes(b"y" * 200)
        total = engine.size(str(tmp))
        assert total == 300

    def test_size_raises_on_file(self, engine, tmp):
        p = tmp / "file.txt"
        p.write_text("x")
        with pytest.raises(NotADirectoryError):
            engine.size(str(p))
