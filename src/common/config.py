"""环境变量加载和 Anthropic 客户端工厂。"""

import os

from dotenv import load_dotenv

# 自动从 .env 文件加载环境变量（如果存在）
load_dotenv()


def get_api_key() -> str:
    """获取 API Key（优先从 .env 加载）。"""
    # 有些代理使用 ANTHROPIC_AUTH_TOKEN 而非 ANTHROPIC_API_KEY
    for var in ("ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_API_KEY"):
        key = os.environ.get(var)
        if key:
            return key
    raise EnvironmentError(
        "请在 .env 文件中设置 ANTHROPIC_API_KEY"
    )


def get_default_model() -> str:
    """获取默认使用的模型 ID。

    环境变量 ANTHROPIC_MODEL 可覆盖默认值。
    SDK 内部也会用 ANTHROPIC_DEFAULT_SONNET_MODEL 等映射。
    """
    return os.environ.get("ANTHROPIC_MODEL") or "claude-sonnet-4-20250514"


def get_client(http_proxy: str | None = None):
    """创建一个 Anthropic 客户端实例。

    用法:
        from src.common.config import get_client
        client = get_client()
        response = client.messages.create(...)

    参数:
        http_proxy: 可选的 HTTP 代理地址，如 "http://127.0.0.1:7897"
    """
    try:
        from anthropic import Anthropic
    except ImportError:
        raise ImportError("请先安装 anthropic: uv add anthropic")

    # httpx 不原生支持 socks:// 代理，而系统可能设置了 ALL_PROXY=socks://...
    # 保存并临时清理，避免 httpx 初始化时报错
    saved = {}
    for var in ("all_proxy", "ALL_PROXY"):
        if var in os.environ:
            saved[var] = os.environ.pop(var)

    try:
        if http_proxy:
            import httpx
            http_client = httpx.Client(proxy=http_proxy)
            return Anthropic(api_key=get_api_key(), http_client=http_client)
        return Anthropic(api_key=get_api_key())
    finally:
        # 恢复原有环境变量（其他工具可能需要）
        os.environ.update(saved)
