"""Tests for FileEngine: file CRUD operations."""

import pytest
from pathlib import Path

from actuation.engines.file_engine import FileEngine


@pytest.fixture
def engine() -> FileEngine:
    return FileEngine()


@pytest.fixture
def tmp(tmp_path: Path) -> Path:
    return tmp_path


class TestCreateFile:
    def test_creates_new_file(self, engine, tmp):
        p = tmp / "hello.txt"
        result = engine.create_file(str(p), content="hello")
        assert result.exists()
        assert result.read_text() == "hello"

    def test_creates_with_empty_content(self, engine, tmp):
        p = tmp / "empty.txt"
        engine.create_file(str(p))
        assert p.exists()
        assert p.read_text() == ""

    def test_creates_parent_dirs(self, engine, tmp):
        p = tmp / "a" / "b" / "c.txt"
        engine.create_file(str(p), content="deep")
        assert p.exists()

    def test_raises_on_existing_file_no_overwrite(self, engine, tmp):
        p = tmp / "exists.txt"
        p.write_text("original")
        with pytest.raises(FileExistsError):
            engine.create_file(str(p), content="new")

    def test_overwrites_when_flag_set(self, engine, tmp):
        p = tmp / "exists.txt"
        p.write_text("original")
        engine.create_file(str(p), content="replaced", overwrite=True)
        assert p.read_text() == "replaced"

    def test_creates_binary_file(self, engine, tmp):
        p = tmp / "data.bin"
        engine.create_file(str(p), content=b"\x00\xFF\x42")
        assert p.read_bytes() == b"\x00\xFF\x42"


class TestReadFile:
    def test_reads_text_file(self, engine, tmp):
        p = tmp / "read.txt"
        p.write_text("content here")
        result = engine.read_file(str(p))
        assert result == "content here"

    def test_reads_binary_file(self, engine, tmp):
        p = tmp / "binary.bin"
        p.write_bytes(b"\x01\x02\x03")
        result = engine.read_file(str(p), binary=True)
        assert result == b"\x01\x02\x03"

    def test_raises_on_missing_file(self, engine, tmp):
        with pytest.raises(FileNotFoundError):
            engine.read_file(str(tmp / "nonexistent.txt"))


class TestWriteFile:
    def test_writes_text(self, engine, tmp):
        p = tmp / "write.txt"
        engine.write_file(str(p), "new content")
        assert p.read_text() == "new content"

    def test_overwrites_existing(self, engine, tmp):
        p = tmp / "overwrite.txt"
        p.write_text("old")
        engine.write_file(str(p), "new")
        assert p.read_text() == "new"

    def test_writes_bytes(self, engine, tmp):
        p = tmp / "data.bin"
        engine.write_file(str(p), b"\xDE\xAD")
        assert p.read_bytes() == b"\xDE\xAD"

    def test_creates_missing_parents(self, engine, tmp):
        p = tmp / "x" / "y" / "z.txt"
        engine.write_file(str(p), "deep")
        assert p.read_text() == "deep"


class TestAppendFile:
    def test_appends_to_existing(self, engine, tmp):
        p = tmp / "append.txt"
        p.write_text("line1\n")
        engine.append_file(str(p), "line2\n")
        assert p.read_text() == "line1\nline2\n"

    def test_creates_file_if_missing(self, engine, tmp):
        p = tmp / "new_append.txt"
        engine.append_file(str(p), "first")
        assert p.read_text() == "first"


class TestRenameFile:
    def test_renames_file(self, engine, tmp):
        p = tmp / "old.txt"
        p.write_text("data")
        new_p = engine.rename_file(str(p), "new.txt")
        assert new_p.exists()
        assert not p.exists()
        assert new_p.name == "new.txt"

    def test_raises_on_missing_source(self, engine, tmp):
        with pytest.raises(FileNotFoundError):
            engine.rename_file(str(tmp / "ghost.txt"), "new.txt")

    def test_raises_if_target_exists(self, engine, tmp):
        src = tmp / "src.txt"
        dst = tmp / "dst.txt"
        src.write_text("a")
        dst.write_text("b")
        with pytest.raises(FileExistsError):
            engine.rename_file(str(src), "dst.txt")


class TestMoveFile:
    def test_moves_file(self, engine, tmp):
        src = tmp / "src.txt"
        src.write_text("move me")
        dst = tmp / "subdir" / "dst.txt"
        result = engine.move_file(str(src), str(dst))
        assert result.exists()
        assert not src.exists()
        assert result.read_text() == "move me"

    def test_raises_on_missing_source(self, engine, tmp):
        with pytest.raises(FileNotFoundError):
            engine.move_file(str(tmp / "missing.txt"), str(tmp / "dst.txt"))


class TestCopyFile:
    def test_copies_file(self, engine, tmp):
        src = tmp / "src.txt"
        src.write_text("copy me")
        dst = tmp / "dst.txt"
        result = engine.copy_file(str(src), str(dst))
        assert result.exists()
        assert src.exists()  # original still present
        assert result.read_text() == "copy me"

    def test_raises_on_existing_dst_no_overwrite(self, engine, tmp):
        src = tmp / "src.txt"
        dst = tmp / "dst.txt"
        src.write_text("a")
        dst.write_text("b")
        with pytest.raises(FileExistsError):
            engine.copy_file(str(src), str(dst))

    def test_overwrites_when_flag_set(self, engine, tmp):
        src = tmp / "src.txt"
        dst = tmp / "dst.txt"
        src.write_text("new")
        dst.write_text("old")
        engine.copy_file(str(src), str(dst), overwrite=True)
        assert dst.read_text() == "new"


class TestDeleteFile:
    def test_deletes_file(self, engine, tmp):
        p = tmp / "delete_me.txt"
        p.write_text("bye")
        engine.delete_file(str(p))
        assert not p.exists()

    def test_raises_on_missing_file(self, engine, tmp):
        with pytest.raises(FileNotFoundError):
            engine.delete_file(str(tmp / "ghost.txt"))

    def test_missing_ok_suppresses_error(self, engine, tmp):
        engine.delete_file(str(tmp / "ghost.txt"), missing_ok=True)  # no exception


class TestActionLog:
    def test_log_grows_with_operations(self, engine, tmp):
        p = tmp / "log_test.txt"
        engine.create_file(str(p), content="x")
        engine.read_file(str(p))
        engine.delete_file(str(p))
        log = engine.action_log()
        assert len(log) == 3

    def test_log_records_operations(self, engine, tmp):
        p = tmp / "op.txt"
        engine.create_file(str(p))
        log = engine.action_log()
        assert log[0].operation == "create"
        assert log[0].success is True

    def test_clear_log(self, engine, tmp):
        p = tmp / "cl.txt"
        engine.create_file(str(p))
        engine.clear_log()
        assert engine.action_log() == []


class TestChecksum:
    def test_checksum_sha256(self, engine, tmp):
        p = tmp / "check.txt"
        p.write_text("deterministic")
        digest = engine.checksum(str(p))
        assert len(digest) == 64  # sha256 hex

    def test_checksum_same_content_same_hash(self, engine, tmp):
        p1 = tmp / "a.txt"
        p2 = tmp / "b.txt"
        p1.write_text("same")
        p2.write_text("same")
        assert engine.checksum(str(p1)) == engine.checksum(str(p2))

    def test_checksum_missing_file_raises(self, engine, tmp):
        with pytest.raises(FileNotFoundError):
            engine.checksum(str(tmp / "missing.txt"))
