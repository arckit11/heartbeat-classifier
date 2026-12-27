from pathlib import Path

import pytest

from heartbeat.data.download import download_file, parse_checksums, parse_records, sha256_of


def test_record_names_cannot_escape_the_folder() -> None:
    assert parse_records("100\nI01\n") == ["100", "I01"]
    with pytest.raises(ValueError):
        parse_records("../100\n")


def test_checksums_are_read() -> None:
    assert parse_checksums("abc 100.hea\ndef 100.dat\n") == {"100.hea": "abc", "100.dat": "def"}


def test_download_keeps_only_a_file_with_the_right_checksum(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.write_bytes(b"beat")
    target = tmp_path / "copy"

    with pytest.raises(ValueError, match="checksum"):
        download_file(source.as_uri(), target, "0" * 64)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["source"]

    download_file(source.as_uri(), target, sha256_of(source))
    assert target.read_bytes() == b"beat"
    source.unlink()
    download_file(source.as_uri(), target, sha256_of(target))  # already there: not fetched again
