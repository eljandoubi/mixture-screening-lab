import importlib.util
import io
from pathlib import Path

import pytest

from mixture_screening.download import ensure_file, sha256_file

# FIPS 180-2 test vector: sha256 of the three bytes "abc".
SHA_ABC = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def fake_opener(payload: bytes, calls: list):
    def opener(url, timeout):
        calls.append(url)
        return FakeResponse(payload)

    return opener


def test_sha256_of_known_vector(tmp_path):
    path = tmp_path / "abc.txt"
    path.write_bytes(b"abc")
    assert sha256_file(path) == SHA_ABC


def test_ensure_file_downloads_and_verifies(tmp_path):
    calls = []
    dest = tmp_path / "sub" / "abc.txt"
    ensure_file("http://x/abc", dest, SHA_ABC, fake_opener(b"abc", calls))
    assert dest.read_bytes() == b"abc"
    assert calls == ["http://x/abc"]
    assert [p.name for p in dest.parent.iterdir()] == ["abc.txt"]


def test_ensure_file_skips_a_file_with_the_right_hash(tmp_path):
    calls = []
    dest = tmp_path / "abc.txt"
    dest.write_bytes(b"abc")
    ensure_file("http://x/abc", dest, SHA_ABC, fake_opener(b"zzz", calls))
    assert calls == []
    assert dest.read_bytes() == b"abc"


def test_ensure_file_rejects_a_wrong_payload_and_leaves_no_file(tmp_path):
    dest = tmp_path / "abc.txt"
    with pytest.raises(ValueError, match="differs from the pinned"):
        ensure_file("http://x/abc", dest, SHA_ABC, fake_opener(b"abd", []))
    assert list(tmp_path.iterdir()) == []


def test_a_transfer_that_breaks_leaves_no_file(tmp_path):
    class Broken(FakeResponse):
        def read(self, *args):
            raise OSError("the connection dropped")

    dest = tmp_path / "abc.txt"
    with pytest.raises(OSError, match="the connection dropped"):
        ensure_file("http://x/abc", dest, SHA_ABC, lambda url, timeout: Broken())
    assert list(tmp_path.iterdir()) == []


def fetch_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "fetch_data.py"
    spec = importlib.util.spec_from_file_location("fetch_data", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fetch_script_pins_every_url_to_the_commit_and_every_file_to_a_hash():
    module = fetch_script()
    for name, (url, sha, size) in {**module.FILES, **module.OPTIONAL}.items():
        assert module.COMMIT in url, name
        assert len(sha) == 64 and set(sha) <= set("0123456789abcdef"), name
        assert size > 0


def test_fetch_script_refuses_a_file_of_another_size(tmp_path):
    module = fetch_script()
    path = tmp_path / "abc.txt"
    path.write_bytes(b"abc")
    assert module.check_size(path, 3) == path
    with pytest.raises(ValueError, match="not the pinned"):
        module.check_size(path, 4)
