from fastapi.testclient import TestClient


def test_root_is_mvp_and_bench_moved(gateway_module):
    with TestClient(gateway_module.app) as c:
        assert "회의 시작" in c.get("/").text
        assert "한국어 Realtime STT 비교" in c.get("/bench").text
        r = c.get("/static/mvp/stream.js")
        assert r.status_code == 200 and "javascript" in r.headers["content-type"]
        assert c.get("/static/../gateway.py").status_code == 404
