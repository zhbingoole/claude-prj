"""Module 07: Agent 循环从零构建

目标：用前面所有 module 的知识，构建一个完整的 Agent。

什么是 Agent？
  一个能**自主**完成任务的程序。核心是循环：
  1. 思考（Think）—— 理解当前状态和下一步
  2. 行动（Act）—— 调用工具或生成回复
  3. 观察（Observe）—— 获取工具执行结果
  4. 重复直到任务完成

这就是 ReAct (Reasoning + Acting) 模式。

注意：使用的 API 可能要求保留 assistant 回复中的 thinking 块（含签名）。
"""

import json
from typing import Any, Callable

from src.common.config import get_client
from src.common.utils import extract_text


# ── 1. 工具定义 ──────────────────────────────────────────────────


TOOLS_DEFINITIONS = [
    {
        "name": "get_weather",
        "description": "查询城市的天气",
        "input_schema": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "城市名称"},
            },
            "required": ["city"],
        },
    },
    {
        "name": "calculator",
        "description": "数学计算",
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "数学表达式"},
            },
            "required": ["expression"],
        },
    },
    {
        "name": "get_time",
        "description": "获取当前时间",
        "input_schema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "search_knowledge",
        "description": "搜索知识库",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "搜索关键词"},
            },
            "required": ["query"],
        },
    },
]


WEATHER_DATA = {
    "北京": {"temp": 25, "condition": "晴"},
    "上海": {"temp": 28, "condition": "多云"},
    "深圳": {"temp": 30, "condition": "雷阵雨"},
    "成都": {"temp": 22, "condition": "阴"},
    "广州": {"temp": 31, "condition": "多云"},
    "哈尔滨": {"temp": 20, "condition": "晴"},
}


def get_weather(city: str) -> str:
    data = WEATHER_DATA.get(city)
    if not data:
        return f"暂无{city}天气数据"
    return json.dumps(data, ensure_ascii=False)


def calculator(expression: str) -> str:
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception as e:
        return f"计算错误: {e}"


def get_time() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def search_knowledge(query: str) -> str:
    db = {
        "python": "Python 是高级编程语言",
        "agent": "Agent = LLM + 工具 + 循环",
        "langchain": "LangChain 是 LLM 应用框架",
    }
    for k, v in db.items():
        if k in query.lower():
            return v
    return f"未找到关于 '{query}' 的信息"


TOOL_REGISTRY: dict[str, Callable] = {
    "get_weather": get_weather,
    "calculator": calculator,
    "get_time": get_time,
    "search_knowledge": search_knowledge,
}


# ── 2. Agent 系统提示词 ──────────────────────────────────────────

AGENT_SYSTEM_PROMPT = """你是 ReAct Agent。你通过「思考→行动→观察」循环完成任务。

工作流程：
1. 分析用户需求
2. 选择并调用合适的工具
3. 根据工具结果继续推理
4. 当信息足够时，给出最终答案

可使用的工具：
{tools_desc}

规则：
- 每次只调用一个工具
- 获得结果后继续分析
- 信息充分时给出答案
- 如果工具返回错误，尝试其他方法
"""


def build_system_prompt() -> str:
    tools_desc = "\n".join(
        f"- {t['name']}: {t['description']}，参数: {json.dumps(t['input_schema'], ensure_ascii=False)}"
        for t in TOOLS_DEFINITIONS
    )
    return AGENT_SYSTEM_PROMPT.format(tools_desc=tools_desc)


# ── 3. Agent 核心类 ──────────────────────────────────────────────


class ReActAgent:
    """从零构建的 ReAct Agent。

    核心循环：
    while not done:
        1. 调用 LLM → 获取回复
        2. 如果回复包含 tool_use → 执行工具 → 结果 + 完整 assistant 消息送回去
        3. 如果回复是文本 → 返回给用户
    """

    def __init__(self, max_turns: int = 10):
        self.client = get_client()
        self.max_turns = max_turns
        self.messages: list[dict] = []
        self.trace: list[dict] = []

    def run(self, user_query: str) -> str:
        """运行 Agent，处理用户问题。"""
        self.messages = [{"role": "user", "content": user_query}]
        print(f"\n🤖 Agent 启动 | 任务: {user_query}\n")

        for turn in range(self.max_turns):
            print(f"─── 第 {turn + 1} 轮 ───")

            response = self.client.messages.create(
                model="claude-sonnet-4-20250514",
                system=build_system_prompt(),
                max_tokens=1000,
                messages=self.messages,
                tools=TOOLS_DEFINITIONS,
            )

            step = {"turn": turn + 1, "blocks": []}
            has_tool_use = False

            # 将 assistant 的全部原始 content 转成 dict 保存
            raw_blocks = []
            for block in response.content:
                step["blocks"].append({
                    "type": block.type,
                    "preview": str(getattr(block, block.type, str(block)))[:80],
                })

                if block.type == "text":
                    raw_blocks.append({"type": "text", "text": block.text})
                    print(f"  💬 {block.text[:80]}...")

                elif block.type == "thinking":
                    # 保留 thinking block（含签名），API 要求回传
                    d = {"type": "thinking", "thinking": block.thinking}
                    if hasattr(block, "signature"):
                        d["signature"] = block.signature
                    raw_blocks.append(d)
                    print(f"  🧠 {block.thinking[:80]}...")

                elif block.type == "tool_use":
                    has_tool_use = True
                    tool_name = block.name
                    tool_input = block.input

                    print(f"  🔧 {tool_name}({json.dumps(tool_input, ensure_ascii=False)})")

                    try:
                        result = TOOL_REGISTRY[tool_name](**tool_input)
                    except Exception as e:
                        result = f"错误: {e}"

                    print(f"     → {result[:80]}")

                    raw_blocks.append({
                        "type": "tool_use", "id": block.id,
                        "name": tool_name, "input": tool_input,
                    })

                    # 先把完整的 assistant 消息（含 thinking）保存
                    self.messages.append({
                        "role": "assistant",
                        "content": raw_blocks,
                    })

                    # 然后发送 tool_result
                    self.messages.append({
                        "role": "user",
                        "content": [{
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": result,
                        }],
                    })

                    step["blocks"][-1]["result"] = result
                    # 每轮只处理一个 tool_use
                    break

            self.trace.append(step)

            if not has_tool_use:
                final = extract_text(response.content)
                print(f"\n✅ Agent 完成！")
                return final

        return "⚠️ 达到最大轮数，任务未完成。"

    def print_trace(self):
        """打印完整的执行轨迹用于调试。"""
        print("\n📋 Agent 执行轨迹:\n")
        for step in self.trace:
            print(f"第 {step['turn']} 轮:")
            for block in step["blocks"]:
                t, p = block["type"], block["preview"]
                print(f"  [{t}] {p}")
            print()


# ── 4. 演示 ──────────────────────────────────────────────────────


def demo_single_task():
    """演示：Agent 完成一次需要多步推理的任务。"""
    agent = ReActAgent()
    result = agent.run("北京和上海哪个城市更热？温差多少？")
    print(f"\n最终答案:\n{result}")


def demo_multi_step():
    """演示：复杂的多步推理任务。"""
    agent = ReActAgent()
    result = agent.run("计算 15 * 24 的结果，然后告诉我当前时间。")
    print(f"\n最终答案:\n{result}")


def demo_with_knowledge():
    """演示：结合知识搜索。"""
    agent = ReActAgent()
    result = agent.run("解释什么是 Agent，并给出一个例子。")
    print(f"\n最终答案:\n{result}")


# ── 入口 ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("🚀 Module 07: 从零构建 ReAct Agent")
    print("=" * 60)

    print("\n" + "=" * 50)
    print("演示 1：多步推理（天气查询 + 比较）")
    demo_single_task()

    print("\n" + "=" * 50)
    print("演示 2：工具链调用（计算 + 时间）")
    demo_multi_step()

    print("\n" + "=" * 50)
    print("演示 3：知识搜索")
    demo_with_knowledge()
