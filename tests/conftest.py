import importlib
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tests.fakes import FakeServer, free_port, start_fake_asr  # noqa: E402


@pytest.fixture
def fake_asr():
    port = free_port()
    srv = start_fake_asr(port)
    yield srv
    srv.stop()


@pytest.fixture
def gateway_module(monkeypatch, tmp_path, fake_asr):
    """server.gateway re-imported with a fake ASR model `fake_asr` and sessions under tmp_path."""
    from common import registry
    monkeypatch.setitem(registry.MODELS, "fake_asr", {"title": "fake", "port": fake_asr.port, "env": "gateway",
                                                      "dir": "", "params_b": 0})
    monkeypatch.setenv("STT_SESSIONS_DIR", str(tmp_path / "sessions"))
    monkeypatch.setenv("STT_LLM_URL", "")
    from server.mvp import live
    live.LIVE.clear()
    live._reaper = None
    import server.gateway as gw
    gw = importlib.reload(gw)
    return gw


@pytest.fixture
def gateway_url(gateway_module):
    """The gateway app served on a free port; yields its ws:// base (…/ws)."""
    port = free_port()
    srv = FakeServer(gateway_module.app, port)
    yield f"ws://127.0.0.1:{port}/ws"
    srv.stop()
