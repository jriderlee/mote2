"""The Apple Silicon guard refuses other platforms with a clear message."""
import pytest

import mote_mlx


@pytest.mark.parametrize("plat,machine,msg", [("linux", "x86_64", "only on Apple Silicon Macs"),
                                              ("win32", "AMD64", "only on Apple Silicon Macs"),
                                              ("darwin", "x86_64", "Rosetta")])
def test_guard_rejects(monkeypatch, plat, machine, msg):
    monkeypatch.setattr(mote_mlx.sys, "platform", plat)
    monkeypatch.setattr(mote_mlx.platform, "machine", lambda: machine)
    with pytest.raises(ImportError, match=msg):
        mote_mlx._check_platform()


def test_guard_accepts_apple_silicon(monkeypatch):
    monkeypatch.setattr(mote_mlx.sys, "platform", "darwin")
    monkeypatch.setattr(mote_mlx.platform, "machine", lambda: "arm64")
    mote_mlx._check_platform()
