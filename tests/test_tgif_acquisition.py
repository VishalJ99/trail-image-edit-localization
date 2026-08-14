import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_script():
    path = ROOT / "scripts" / "acquire_tgif2.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


def test_all_archives_are_size_and_checksum_pinned():
    module = load_script()
    assert len(module.ARCHIVES) == 15
    assert sum(row.expected_bytes for row in module.ARCHIVES) == module.TOTAL_EXPECTED_BYTES
    assert all(len(row.expected_sha256) == 64 for row in module.ARCHIVES)
    assert len({row.expected_sha256 for row in module.ARCHIVES}) == 15


def test_verify_archive_checks_content(tmp_path):
    module = load_script()
    payload = b"frozen archive bytes"
    path = tmp_path / "archive.tar.gz"
    path.write_bytes(payload)
    archive = module.Archive(
        "test",
        "token",
        "share",
        "archive.tar.gz",
        len(payload),
        hashlib.sha256(payload).hexdigest(),
    )
    module.verify_archive(path, archive)
    path.write_bytes(b"changed archive bytes")
    with pytest.raises(RuntimeError, match="checksum mismatch|wrong size"):
        module.verify_archive(path, archive)
