r"""文档问答服务：一个页面 + 一个基于本地文档回答的接口。

链路：
    question → 检索文档（rag_lite）→ 拼 prompt → 调模型 → 带出处返回 / 或拒答

跑法：
    .venv\Scripts\python.exe web_server.py
然后打开 http://127.0.0.1:8000
"""

import os

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

import rag_lite

app = FastAPI()

# 方便你直接双击 html 也能调通（同源访问时用不到）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

HERE = os.path.dirname(os.path.abspath(__file__))

# 检索器只建一次，所有请求共用。建索引要读文件、算词频，每个请求建一次太浪费。
retriever = rag_lite.Retriever()
print(f"[启动] 已加载 {len({c['file'] for c in retriever.chunks})} 份文档，"
      f"{len(retriever.chunks)} 个检索块")


# 前端规定：必须发来一个叫 question 的字符串
class Req(BaseModel):
    question: str


# 打开 http://127.0.0.1:8000 时，把 page.html 这个文件递过去
@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "page.html"))


# 部署后用来探活：能连通、索引在、配置读得到
@app.get("/health")
def health():
    return {"status": "ok",
            "docs": len({c["file"] for c in retriever.chunks}),
            "chunks": len(retriever.chunks),
            "model": rag_lite.MODEL}


# 前端 fetch 敲的就是这扇门
@app.post("/chat")
def chat(req: Req):
    print("用户问：", req.question)

    try:
        result = rag_lite.answer(req.question, retriever=retriever)
    except Exception as e:
        # 模型没开、超时、配置写错，都会走到这里
        return {"answer": f"出错了：{type(e).__name__}: {e}",
                "sources": [], "hits": [], "refused": True, "reason": "调用异常"}

    print("回答：", result["answer"], "| 拒答:", result["refused"], "|", result["reason"])
    return result


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)