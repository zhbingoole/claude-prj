"""Module 08: Agent 模式 —— Router、Multi-Agent、Guardrails

目标：超越单一 Agent 循环，探索常见的 Agent 架构模式。

模式 1 — Router（路由器）: 一个分类器 Agent 决定用哪个专家 Agent
模式 2 — Tool Orchestrator（工具编排器）: 链式调用工具
模式 3 — Multi-Agent（多 Agent 协作）: 多个 Agent 各司其职
"""

import json
from typing import Any

from src.common.config import get_client
from src.common.utils import extract_text


# ── 模式 1: Router Agent ─────────────────────────────────────────

ROUTER_SYSTEM_PROMPT = """你是路由器。分析用户问题，只输出 JSON：

{"intent": "weather" | "math" | "knowledge" | "other", "confidence": 0-1}
"""


def classify_intent(user_query: str) -> str:
    """用 LLM 做意图分类。"""
    client = get_client()
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        system=ROUTER_SYSTEM_PROMPT,
        max_tokens=100,
        messages=[{"role": "user", "content": user_query}],
    )
    text = extract_text(response.content)
    try:
        result = json.loads(text)
        return result.get("intent", "other")
    except json.JSONDecodeError:
        # 从文本中提取
        for intent in ("weather", "math", "knowledge"):
            if intent in text:
                return intent
        return "other"


def handle_weather(query: str) -> str:
    return f"[天气 Agent] 处理: {query} → 晴天，25°C"


def handle_math(query: str) -> str:
    return f"[数学 Agent] 处理: {query} → 42"


def handle_knowledge(query: str) -> str:
    client = get_client()
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=200,
        messages=[{"role": "user", "content": query}],
    )
    return f"[知识 Agent] {extract_text(response.content)}"


HANDLERS = {
    "weather": handle_weather,
    "math": handle_math,
    "knowledge": handle_knowledge,
}


def router_agent(user_query: str) -> str:
    """Router Agent：先分类，后分发。"""
    intent = classify_intent(user_query)
    handler = HANDLERS.get(intent, lambda q: f"[默认] 我不确定如何处理: {q}")
    result = handler(user_query)
    print(f"🔀 路由: {intent} → {result}")
    return result


# ── 模式 2: Multi-Agent 协作 ────────────────────────────────────


CODER_SYSTEM = "你是一个 Python 程序员。写简短可运行的代码。只输出代码，不用解释。"
REVIEWER_SYSTEM = "你是一个代码审查员。审查以下代码，指出问题。给出 1-2 句评价。"


def coder_agent(task: str) -> str:
    client = get_client()
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        system=CODER_SYSTEM,
        max_tokens=300,
        messages=[{"role": "user", "content": task}],
    )
    return extract_text(response.content)


def reviewer_agent(code: str) -> str:
    client = get_client()
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        system=REVIEWER_SYSTEM,
        max_tokens=200,
        messages=[{"role": "user", "content": code}],
    )
    return extract_text(response.content)


def multi_agent_coding(task: str) -> tuple[str, str]:
    """编码 Agent + 审查 Agent 协作。"""
    print(f"📋 任务: {task}")

    code = coder_agent(task)
    print(f"\n👨‍💻 编码 Agent 输出:\n{code}")

    review = reviewer_agent(code)
    print(f"\n🔍 审查 Agent 反馈:\n{review}")

    return code, review


# ── 入口 ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("🚀 Module 08: Agent 模式\n")

    print("=" * 50)
    print("模式 1: Router Agent")
    for query in ["北京天气怎么样？", "计算 2+2", "解释什么是装饰器", "你好"]:
        router_agent(query)

    print("\n" + "=" * 50)
    print("模式 2: Multi-Agent 协作（编码 + 审查）")
    multi_agent_coding("写一个计算斐波那契数列的 Python 函数")
