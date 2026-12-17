r"""把三个工具挂到 MCP 上，任何 MCP 客户端都能直接用。

这一层只做「协议适配」，不重写业务：
工具逻辑仍然是 agent.ToolBox 里的那三个方法，这里只是把它们按 MCP 的方式
暴露出去，让 Claude Desktop、Cursor 或者别的 agent 也能调到同一套检索和算数。

跑法：
    .\.venv\Scripts\python.exe mcp_server.py          # stdio，给客户端用

接到 Claude Desktop 的配置长这样（claude_desktop_config.json）：
    {
      "mcpServers": {
        "doc-assistant": {
          "command": "C:\\...\\doc-assistant-agent\\.venv\\Scripts\\python.exe",
          "args": ["C:\\...\\doc-assistant-agent\\mcp_server.py"]
        }
      }
    }

一个要注意的坑：MCP 的工具是**无状态**的，但 ToolBox 里带着
empty_streak / calc_used / touched 这些"这一轮对话"的状态。
这里用模块级单例共享，等于假设「单机、单人、串行调用」。
多用户同时用会串台，那时候要把状态挪到 session 里（FastMCP 的 lifespan 或
按 session_id 建 box），而不是继续共享。
"""

import sys
import time

from fastmcp import FastMCP

import agent
import rag_lite

mcp = FastMCP(
    "doc-assistant",
    instructions=(
        "公司制度问答工具。回答制度类问题前先用 search_policy 查到原文，"
        "需要精读某份文档时用 read_document，需要乘加求合计时用 calc。"
        "资料里没有的内容不要编，直接说资料中未提及。"
    ),
)

# 单机单用户：索引和工具状态只建一次。
# 索引读 52 份 md、算 BM25，每次调用都建一遍太浪费。
_RETRIEVER = rag_lite.Retriever()
_BOX = agent.ToolBox(_RETRIEVER)

IDLE_RESET = 60.0        # 秒。两次调用间隔超过它，就当「换了一个问题」
_last_call = 0.0


def _box():
    """取工具箱；隔了一段时间就当新一轮问答，把这一轮的计数清掉。

    为什么必须清：calc_used 是「一道题最多算两次」的预算，empty_streak 是
    「连续三次查不到就别查了」的熔断——它们描述一次提问过程，但 MCP 服务是
    长驻进程，进程里没有「一次提问」这个边界。不清理的话，服务跑一阵之后
    calc 会永久返回「算数已经做过两次了」，检索也会一直劝模型放弃。

    这里用「空闲 60 秒」近似切分会话。它不是真的会话隔离——同一个客户端
    一分钟内连问两题，仍然共用一份预算。真要隔离，得按 MCP session 建 box。
    """
    global _last_call
    now = time.monotonic()
    if now - _last_call > IDLE_RESET:
        _BOX.reset()
        _BOX.touched.clear()      # MCP 路径不返回 sources，这批候选只占内存
    _last_call = now
    return _BOX


# 注意：这里的 docstring 会被 MCP 当成工具的 description 发给客户端，
# 所以它是「给模型看的提示词」，不是写给人看的注释。改之前想清楚。
@mcp.tool()
def search_policy(query: str) -> str:
    """按关键词在公司制度文档里检索，返回最相关的几段原文和它们的文件名、小节名。

    Args:
        query: 检索词。用文档里的正式说法，例如「住宿费上限」「年休假」「开放时间」。
    """
    return _box().search_policy(query)


@mcp.tool()
def read_document(file: str, section: str = "") -> str:
    """读某份制度文档。只给 file 时列出它的全部小节；再给 section 时返回那一节的原文。

    Args:
        file: 文件名，例如 差旅报销.md。
        section: 小节名，例如 一、住宿费上限。不填则只列小节。
    """
    return _box().read_document(file, section)


@mcp.tool()
def calc(expression: str) -> str:
    """做四则运算。问题里需要乘、加、求合计时用它，不要自己心算。

    Args:
        expression: 只含数字和 + - * / % ( ) 的算式，例如 4*600。
    """
    return _box().calc(expression)


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8")
    mcp.run()          # 默认 stdio：由客户端拉起进程，通过标准输入输出通信
