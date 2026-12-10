"""所有配置集中在这一处，别的文件都从这里 import。

好处：以后要换模型、换地址，只改 .env 或这一个文件，不用满项目找。
"""

import os

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")   # 别联网拉价格表

from dotenv import load_dotenv

load_dotenv()   # 把 .env 里的三行读进环境变量

MODEL = os.getenv("LLM_MODEL", "ollama/qwen2.5:3b")
BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434")
API_KEY = os.getenv("LLM_API_KEY", "ollama")