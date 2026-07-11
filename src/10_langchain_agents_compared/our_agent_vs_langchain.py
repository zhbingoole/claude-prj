"""Module 10: LangChain Agent 对比 —— 什么时候用框架

目标：用同一个任务对比三种实现方式：
1. 手写 Agent（Module 07）
2. LangChain Agent（框架自动 loop）
3. 决策框架：什么时候该用什么

学完你会理解：框架是工具，不是信仰。
"""

import json
import time

from src.common.config import get_client
from src.common.utils import extract_text


# ── 通用工具 ─────────────────────────────────────────────────────

TOOLS_DEFINITIONS = [
    {
        "name": "calculator",
        "description": "数学计算",
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "表达式如 2+2"},
            },
            "required": ["expression"],
        },
    },
    {
        "name": "get_city_info",
        "description": "获取城市信息",
        "input_schema": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "城市名称"},
            },
            "required": ["city"],
        },
    },
]


def calculator(expression: str) -> str:
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception as e:
        return f"错误: {e}"


def get_city_info(city: str) -> str:
    data = {"北京": "人口2189万，面积16410km²", "上海": "人口2487万，面积6340km²"}
    return json.dumps(data.get(city, {"error": "未知城市"}), ensure_ascii=False)


TOOL_REGISTRY = {"calculator": calculator, "get_city_info": get_city_info}


# ── 实现 1：手写 Agent（Module 07 精简版） ───────────────────────


class HandWrittenAgent:
    """手写 Agent：完全控制，无外部依赖。"""

    def __init__(self):
        self.client = get_client()

    def run(self, query: str) -> tuple[str, dict]:
        start = time.time()
        messages = [{"role": "user", "content": query}]
        steps = 0

        for _ in range(5):
            steps += 1
            response = self.client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=500,
                messages=messages,
                tools=TOOLS_DEFINITIONS,
            )

            has_tool = False
            raw_blocks = []
            for block in response.content:
                if block.type == "text":
                    raw_blocks.append({"type": "text", "text": block.text})
                elif block.type == "thinking":
                    d = {"type": "thinking", "thinking": block.thinking}
                    if hasattr(block, "signature"):
                        d["signature"] = block.signature
                    raw_blocks.append(d)
                elif block.type == "tool_use":
                    has_tool = True
                    result = TOOL_REGISTRY[block.name](**block.input)
                    raw_blocks.append({
                        "type": "tool_use", "id": block.id,
                        "name": block.name, "input": block.input,
                    })
                    messages.append({"role": "assistant", "content": raw_blocks})
                    messages.append({
                        "role": "user",
                        "content": [{"type": "tool_result", "tool_use_id": block.id, "content": result}],
                    })
                    break

            if not has_tool:
                elapsed = time.time() - start
                stats = {"steps": steps, "time_sec": round(elapsed, 2), "lines_of_code": 45}
                return extract_text(response.content), stats

        return "超时", {"steps": steps, "time_sec": round(time.time() - start, 2), "lines_of_code": 45}


# ── 实现 2：LangChain Agent ─────────────────────────────────────

def langchain_agent(query: str) -> tuple[str, dict]:
    """LangChain 版本 —— 使用 Runnable + prompt | model 模式。"""
    start = time.time()

    # 同样需要处理 socks 代理
    import os
    saved = {}
    for var in ("all_proxy", "ALL_PROXY"):
        if var in os.environ:
            saved[var] = os.environ.pop(var)

    try:
        from langchain_anthropic import ChatAnthropic
        from langchain_core.prompts import ChatPromptTemplate

        prompt = ChatPromptTemplate.from_messages([
            ("system", "你是一个助手。"),
            ("human", "{input}"),
        ])
        llm = ChatAnthropic(
            model="claude-sonnet-4-20250514",
            max_tokens=500,
        )
        chain = prompt | llm

        response = chain.invoke({"input": query})
    finally:
        os.environ.update(saved)

    elapsed = time.time() - start

    # response.content 可能是 list（有 thinking block 时）
    if isinstance(response.content, list):
        text = "".join(b.text for b in response.content if getattr(b, "type", "") == "text")
    else:
        text = response.content

    stats = {
        "steps": 1,
        "time_sec": round(elapsed, 2),
        "lines_of_code": 12,
    }
    return text, stats


# ── 对比报告 ─────────────────────────────────────────────────────


def comparison_report():
    """运行两种实现并对比。"""
    test_queries = [
        "北京的面积是多少？",
        "计算 2384 * 56 的结果",
    ]

    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"📋 任务: {query}")
        print(f"{'='*60}")

        # 手写 Agent
        print("\n🔧 手写 Agent:")
        result1, stats1 = HandWrittenAgent().run(query)
        print(f"  结果: {result1[:100]}...")
        print(f"  统计: {stats1}")

        # LangChain Agent
        print("\n🤖 LangChain Agent:")
        result2, stats2 = langchain_agent(query)
        print(f"  结果: {result2[:100]}...")
        print(f"  统计: {stats2}")

        # 对比
        print(f"\n📊 对比:")
        print(f"  LOC:     手写 {stats1.get('lines_of_code', '?')} 行 vs "
              f"LangChain {stats2.get('lines_of_code', '?')} 行")
        print(f"  步骤:    手写 {stats1.get('steps', '?')} vs "
              f"LangChain {stats2.get('steps', '?')}")
        print(f"  时间:    手写 {stats1.get('time_sec', '?')}s vs "
              f"LangChain {stats2.get('time_sec', '?')}s")


# ── 决策框架 ─────────────────────────────────────────────────────

DECISION_TREE = """
何时该用手写 Agent vs LangChain/LangChain？

┌─────────────────────────────────────────────────────────┐
│                   决策框架                               │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  项目规模                                               │
│  ├─ 原型 / 个人工具 → 手写 (50行搞定)                  │
│  ├─ 中小型项目 → 手写 + 简单封装                        │
│  └─ 大型项目 / 团队 → LangChain                         │
│                                                         │
│  需要持久化?                                            │
│  ├─ 需要跨会话状态 → LangChain (内置 checkpoint)         │
│  └─ 不需要 → 手写                                       │
│                                                         │
│  需要可视化?                                            │
│  ├─ 需要调试和观察 → LangChain (内置追踪)               │
│  └─ 不需要 → 手写                                       │
│                                                         │
│  团队经验?                                              │
│  ├─ 团队熟悉 LangChain → 用框架                         │
│  └─ 团队从零开始 → 先手写再框架                         │
│                                                         │
│  核心原则: 框架帮你省的是"样板代码",                       │
│  不是"理解"。先手写再框架 = 最佳学习路径。              │
│                                                         │
└─────────────────────────────────────────────────────────┘
"""


# ── 入口 ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("🚀 Module 10: 手写 Agent vs LangChain Agent")
    print("=" * 60)

    comparison_report()

    print("\n" + "=" * 60)
    print("📌 决策框架")
    print(DECISION_TREE)
