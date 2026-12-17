"""HTTP 接口：探活、问答、异常兜底。

用 FastAPI 的 TestClient，不起 uvicorn、不调模型（rag_lite.answer 被换掉），
所以整组是毫秒级，可以进 CI。
"""

import pytest
from fastapi.testclient import TestClient

import rag_lite
from conftest import reply


@pytest.fixture(scope="module")
def client():
    import web_server                      # 导入时就会建索引并打印加载行
    return TestClient(web_server.app)


class TestHealth:
    def test_探活返回索引规模(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["chunks"] > 100
        assert body["docs"] >= 50
        assert body["model"]

    def test_首页返回页面(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert "html" in r.headers.get("content-type", "")


class TestChat:
    def test_正常问答原样透传结果(self, client, monkeypatch):
        fake = {"answer": "600 元", "sources": [{"file": "差旅报销.md", "section": "一、住宿费上限", "score": 6.1}],
                "hits": [], "refused": False, "reason": ""}
        monkeypatch.setattr(rag_lite, "answer", lambda q, retriever=None: fake)
        r = client.post("/chat", json={"question": "住宿能报多少"})
        assert r.status_code == 200
        assert r.json() == fake

    def test_拒答也返回200(self, client, monkeypatch):
        # 拒答是正常业务结果，不是错误，前端靠 refused 字段区分
        monkeypatch.setattr(rag_lite, "answer", lambda q, retriever=None: {
            "answer": rag_lite.REFUSAL, "sources": [], "hits": [],
            "refused": True, "reason": "模型判定资料不足"})
        r = client.post("/chat", json={"question": "公司股价多少"})
        assert r.status_code == 200
        assert r.json()["refused"] is True

    def test_模型挂了返回结构化错误而不是500(self, client, monkeypatch):
        # ollama 没启动时用户不该看到一屏 traceback
        def boom(*a, **k):
            raise ConnectionError("ollama 没开")
        monkeypatch.setattr(rag_lite, "answer", boom)
        r = client.post("/chat", json={"question": "住宿能报多少"})
        assert r.status_code == 200
        body = r.json()
        assert body["refused"] is True
        assert body["reason"] == "调用异常"
        assert "ConnectionError" in body["answer"]
        assert body["sources"] == []

    def test_缺question字段返回422(self, client):
        assert client.post("/chat", json={}).status_code == 422
