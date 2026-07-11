"""Module 01: Raw HTTP — 直接 POST JSON 调用 LLM

目标：理解所有 SDK 的底层 —— 就是一次 HTTP 请求。

本模块只用 httpx（没有 Anthropic SDK），直接向
https://api.anthropic.com/v1/messages 发送 HTTP POST 请求，
看到请求和响应的完整结构，理解 SDK 帮我们封装了什么。
"""

import json
import os
from typing import Any

import httpx

# ── 1. 构建请求 ──────────────────────────────────────────────────

API_VERSION = "2023-06-01"

# 默认端点是 Anthropic 官方地址，但可通过 ANTHROPIC_BASE_URL 环境变量覆盖。
# 例如 DeepSeek 兼容端点: https://api.deepseek.com/anthropic
# SDK (anthropic Python 包) 也会自动读取这个环境变量。
_DEFAULT_BASE = "https://api.anthropic.com"


def get_base_url() -> str:
    """获取 API 基础地址。

    优先使用 ANTHROPIC_BASE_URL 环境变量，
    否则回退到 Anthropic 官方地址。
    """
    from dotenv import load_dotenv
    load_dotenv()
    return os.environ.get("ANTHROPIC_BASE_URL", _DEFAULT_BASE).rstrip("/")


def get_api_url() -> str:
    """组装完整的 Messages API URL。"""
    return f"{get_base_url()}/v1/messages"


def get_api_key() -> str:
    """获取 API Key（优先从 .env 加载）。

    如果设置了 ANTHROPIC_AUTH_TOKEN，也优先使用它。
    """
    from dotenv import load_dotenv
    load_dotenv()

    # 有些代理使用 ANTHROPIC_AUTH_TOKEN 而非 ANTHROPIC_API_KEY
    for var in ("ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_API_KEY"):
        key = os.environ.get(var)
        if key:
            return key

    raise EnvironmentError(
        "请在 .env 文件中设置 ANTHROPIC_API_KEY"
    )


def build_headers(api_key: str) -> dict[str, str]:
    """构建 HTTP 请求头。

    x-api-key: 认证凭据
    anthropic-version: API 版本号
    content-type: 告诉服务器我们发的是 JSON
    """
    return {
        "x-api-key": api_key,
        "anthropic-version": API_VERSION,
        "content-type": "application/json",
    }


def build_request_body(
    model: str,
    messages: list[dict[str, str]],
    system: str | None = None,
    max_tokens: int = 1024,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """构建请求体。

    Messages API 的请求结构：
    {
        "model": "模型ID",
        "max_tokens": 最大输出长度,
        "system": "系统提示（可选）",
        "messages": [
            {"role": "user", "content": "你好"},
            {"role": "assistant", "content": "你好！有什么可以帮助你？"}
        ],
        "temperature": 生成随机性（0-1）
    }
    """
    body: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": messages,
        "temperature": temperature,
    }
    if system:
        body["system"] = system
    return body


# ── 2. 发送请求 ──────────────────────────────────────────────────


def send_message(
    body: dict[str, Any],
    headers: dict[str, str],
    timeout: int = 60,
) -> dict[str, Any]:
    """用 httpx 发送 POST 请求到 Anthropic API。

    这是最核心的函数 —— 所有 LLM 调用最终都是这样一次 HTTP 请求。
    httpx 替我们处理了：连接池、超时、SSL 校验。
    但请求体和响应体都是我们亲手构建和解析的 JSON。
    """
    # httpx 不原生支持 socks:// 代理，临时清理
    saved = {}
    for var in ("all_proxy", "ALL_PROXY"):
        if var in os.environ:
            saved[var] = os.environ.pop(var)

    try:
        with httpx.Client(timeout=httpx.Timeout(timeout)) as client:
            response = client.post(get_api_url(), json=body, headers=headers)

            # 如果请求失败，打印错误信息
            if response.status_code != 200:
                print(f"❌ HTTP {response.status_code}: {response.text}")
                response.raise_for_status()

            return response.json()
    finally:
        os.environ.update(saved)


# ── 3. 解析响应 ──────────────────────────────────────────────────


def print_response(data: dict[str, Any]) -> None:
    """打印响应中的重要字段。

    Messages API 的响应结构：
    {
        "id": "msg_...",
        "type": "message",
        "role": "assistant",
        "content": [
            {"type": "text", "text": "回复内容"},
            {"type": "thinking", "thinking": "思考过程"},  # 有的模型支持
        ],
        "model": "模型ID",
        "stop_reason": "end_turn | max_tokens | stop_sequence",
        "usage": {
            "input_tokens": 输入令牌数,
            "output_tokens": 输出令牌数,
        }
    }
    """
    print(f"消息 ID: {data.get('id', '?')}")
    print(f"模型: {data.get('model', '?')}")
    print(f"停止原因: {data.get('stop_reason', '?')}")

    usage = data.get("usage", {})
    print(f"Tokens: ↑{usage.get('input_tokens', '?')}  ↓{usage.get('output_tokens', '?')}")

    for block in data.get("content", []):
        if block["type"] == "text":
            print(f"\n--- 回复 ---\n{block['text']}")
        elif block["type"] == "thinking":
            print(f"\n--- 思考过程 ---\n{block['thinking']}")


# ── 4. 查看原始数据（调试用） ────────────────────────────────────


def dump_request(body: dict[str, Any]) -> None:
    """打印即将发送的请求体（用于学习）。"""
    print("=" * 50)
    print("📤 发送的请求体:")
    print("=" * 50)
    print(json.dumps(body, ensure_ascii=False, indent=2))
    print()


def dump_response(data: dict[str, Any]) -> None:
    """打印完整的原始响应（用于学习）。"""
    print("=" * 50)
    print("📥 收到的完整响应:")
    print("=" * 50)
    print(json.dumps(data, ensure_ascii=False, indent=2))
    print()


# ── 5. 一站式函数 ────────────────────────────────────────────────


def raw_chat(
    user_message: str,
    model: str = "claude-sonnet-4-20250514",
    system: str | None = None,
    max_tokens: int = 1024,
    verbose: bool = False,
) -> str:
    """一站式函数：用 Raw HTTP 调用 LLM 并返回回复文本。

    这是最简单的入口 —— 传入用户消息，返回模型回复。
    verbose=True 可以查看更多调试信息。
    """
    api_key = get_api_key()
    headers = build_headers(api_key)
    body = build_request_body(
        model=model,
        messages=[{"role": "user", "content": user_message}],
        system=system,
        max_tokens=max_tokens,
    )

    if verbose:
        dump_request(body)

    data = send_message(body, headers)
    output = data.get("usage", {})

    if verbose:
        dump_response(data)
    else:
        print_response(data)

    # 提取文本回复（跳过 thinking 块）
    texts = [
        block["text"]
        for block in data.get("content", [])
        if block["type"] == "text"
    ]
    return "\n".join(texts)


# ── 6. 入口 ──────────────────────────────────────────────────────

if __name__ == "__main__":
    print("🚀 Module 01: Raw HTTP 调用演示\n")

    # 6a. 详细模式：看完整请求和响应
    raw_chat("你好！你是谁？", verbose=True)

    print("\n" + "=" * 50 + "\n")

    # 6b. 简洁模式：只看结果
    reply = raw_chat("用一句诗描述编程的乐趣。", verbose=False)
    print(f"\n回复摘要: {reply[:100]}...")
