import pytest

from pipeline_installer import switcher


@pytest.fixture()
def fake_downloads(monkeypatch):
    """Downloads write a tiny file, and presence (not size) counts as installed."""
    fetched = []

    def fake(url, dest, size=0, sha256="", token="", progress=None, cancel=None):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"x")
        fetched.append(dest.name)
        if progress:
            progress(size, size)
        return dest

    monkeypatch.setattr(switcher, "download", fake)
    monkeypatch.setattr(switcher, "_present", lambda c, e: (c.root / e.dest).is_file())
    monkeypatch.setattr(switcher, "disk_free_gb", lambda p: 500.0)
    monkeypatch.setattr(switcher, "free_memory", lambda url: None)
    return fetched
