"""Module 04: Tool Calling 从零 —— Agent 的原子操作

这是整个项目**最关键**的一课。

目标：手动实现 Tool Calling 的完整循环，理解 agent 的基础操作。

## 什么是 Tool Calling？

模型本身不能"执行"任何操作——它只能生成文本。
Tool Calling 让模型可以：
1. 输出一个结构化的"工具调用"请求
2. 我们拦截这个请求，执行对应的函数
3. 把结果返回给模型
4. 模型基于结果继续推理

这就是 Agent 的基础：**推理 → 行动 → 观察 → 重复**
"""

import json
from typing import Any, Callable

from src.common.config import get_client
from src.common.utils import extract_text


# ── 1. 定义工具函数 ──────────────────────────────────────────────


def get_weather(city: str) -> str:
    """获取城市的当前天气（模拟数据）。"""
    data = {
        "北京": "晴，25°C，空气质量良好",
        "上海": "多云，28°C，湿度较高",
        "深圳": "雷阵雨，30°C，带伞",
        "成都": "阴，22°C，空气质量一般",
    }
    return data.get(city, f"暂无 {city} 的天气数据")


def calculator(expression: str) -> str:
    """执行数学计算。"""
    try:
        import ast
        result = eval(expression, {"__builtins__": {}}, {})
        return f"{expression} = {result}"
    except Exception as e:
        return f"计算错误: {e}"


def search_web(query: str) -> str:
    """网络搜索（模拟数据）。"""
    results = {
        "python": "Python 是一种广泛使用的解释型、高级编程语言。",
        "langchain": "LangChain 是一个用于构建 LLM 应用的框架。",
        "agent": "AI Agent 是能自主感知环境并采取行动的系统。",
    }
    for key, value in results.items():
        if key in query.lower():
            return value
    return f"搜索 '{query}' 的结果：暂无相关内容。"


# ── 2. 工具注册表 ────────────────────────────────────────────────


TOOL_REGISTRY: dict[str, Callable] = {
    "get_weather": get_weather,
    "calculator": calculator,
    "search_web": search_web,
}


# ── 3. 工具定义（JSON Schema） ────────────────────────────────────
#
# 这是模型理解的工具描述。每个工具需要：
#   - name: 工具名（模型用它来选择）
#   - description: 工具做什么（模型用它来决定何时调用）
#   - input_schema: 参数结构（JSON Schema 格式）
#

TOOLS_DEFINITIONS = [
    {
        "name": "get_weather",
        "description": "查询某个城市的当前天气",
        "input_schema": {
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "城市名称，如 北京、上海",
                }
            },
            "required": ["city"],
        },
    },
    {
        "name": "calculator",
        "description": "执行数学表达式计算",
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "数学表达式，如 2 + 2 * 3",
                }
            },
            "required": ["expression"],
        },
    },
    {
        "name": "search_web",
        "description": "搜索网络获取信息",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "搜索关键词",
                }
            },
            "required": ["query"],
        },
    },
]


# ── 4. 手动 Tool Calling 循环（核心！） ──────────────────────────
#
# 这是 Agent 的核心机制。步骤是：
#
# Step 1: 发送消息（含工具定义）→ 模型返回 tool_use 或文本
# Step 2: 如果模型返回 tool_use:
#   a) 解析 tool_use 块（获取 name, id, input）
#   b) 查找并执行对应的函数
#   c) 把结果包装成 tool_result 消息
#   d) 追加到对话历史，重新调用模型
# Step 3: 如果模型返回文本（最终答案），结束循环


def manual_tool_loop(user_query: str, max_turns: int = 5) -> str:
    """手动实现 Tool Calling 循环。

    这是理解 Agent 的关键函数。全程不使用 SDK 的 tool 参数，
    而是手动解析 content blocks。
    """
    client = get_client()
    messages: list[dict] = [{"role": "user", "content": user_query}]

    for turn in range(max_turns):
        print(f"\n{'='*50}")
        print(f"🔄 第 {turn + 1} 轮")
        print(f"{'='*50}")

        # Step 1: 调用模型（传入 tools 定义）
        # tools 参数告诉模型："你能调用这些函数"
        # 模型决定何时调用、传什么参数
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=500,
            messages=messages,
            tools=TOOLS_DEFINITIONS,
        )

        # 检查是否有 tool_use
        has_tool_use = any(b.type == "tool_use" for b in response.content)

        if not has_tool_use:
            # 模型返回了文本 → 最终答案
            print("📝 模型返回最终答案（无工具调用）")
            text = extract_text(response.content)
            return text

        # Step 2: 遍历 content blocks，处理每个 tool_use
        assistant_content = []
        for block in response.content:
            if block.type == "text":
                assistant_content.append({"type": "text", "text": block.text})
                print(f"💬 模型思考: {block.text[:100]}...")
            elif block.type == "thinking":
                print(f"🧠 模型推理: {block.thinking[:100]}...")
            elif block.type == "tool_use":
                tool_name = block.name
                tool_input = block.input
                tool_id = block.id

                print(f"🔧 工具调用: {tool_name}({tool_input})")

                # Step 2a: 执行工具函数
                tool_fn = TOOL_REGISTRY.get(tool_name)
                if tool_fn:
                    try:
                        result = tool_fn(**tool_input)
                    except Exception as e:
                        result = f"工具执行失败: {e}"
                else:
                    result = f"未知工具: {tool_name}"

                print(f"   ➜ 结果: {result}")

                assistant_content.append({
                    "type": "tool_use",
                    "id": tool_id,
                    "name": tool_name,
                    "input": tool_input,
                })

                # Step 2b: 构造 tool_result 并立即追加到 messages
                messages.append({"role": "assistant", "content": assistant_content.copy()})
                messages.append({
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": tool_id,
                        "content": result,
                    }],
                })
                assistant_content = []  # 重置，下次循环重新构建

    return "达到最大轮数，未得到最终答案。"


# ── 5. SDK 自动 Tool Calling ─────────────────────────────────────
#
# 有了上面的手动循环理解，现在看 SDK 做了什么：
# 我们传 tools 参数，SDK 在底层做同样的事情。


def sdk_tool_call(user_query: str) -> str:
    """使用 SDK 的 tool calling 支持。

    对比 manual_tool_loop:
    - SDK 自动解析 tool_use
    - 但我们仍然需要手动执行函数和构造 tool_result
    """
    client = get_client()
    messages = [{"role": "user", "content": user_query}]

    print("🔧 使用 SDK tool calling（类型安全的 tool 定义）")

    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=500,
        messages=messages,
        tools=TOOLS_DEFINITIONS,  # ← SDK 会自动处理 tool 定义
    )

    for block in response.content:
        if block.type == "tool_use":
            print(f"\n🔧 工具: {block.name}")
            print(f"   参数: {block.input}")

            # 手动执行（SDK 不做这一步）
            result = TOOL_REGISTRY[block.name](**block.input)
            print(f"   结果: {result}")

    return extract_text(response.content)


# ── 6. 完整 Agent 循环（SDK 风格） ──────────────────────────────


def full_tool_loop(user_query: str, max_turns: int = 5) -> str:
    """完整的 tool calling agent 循环（推荐方式）。

    结合手动循环的理解和 SDK 的类型安全。
    """
    client = get_client()
    messages = [{"role": "user", "content": user_query}]
    print(f"👤 用户: {user_query}")

    for turn in range(max_turns):
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=500,
            messages=messages,
            tools=TOOLS_DEFINITIONS,
        )

        # 处理所有内容块
        assistant_content = []
        for block in response.content:
            if block.type == "text":
                assistant_content.append({"type": "text", "text": block.text})
            elif block.type == "tool_use":
                name, input_data = block.name, block.input
                result = TOOL_REGISTRY[name](**input_data)
                print(f"🔧 {name}({input_data}) → {result}")

                assistant_content.append({
                    "type": "tool_use", "id": block.id,
                    "name": name, "input": input_data,
                })
                messages.append({"role": "assistant", "content": assistant_content})
                messages.append({
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": block.id, "content": result}],
                })
                break  # 每次只处理一个 tool_use
        else:
            # 没有 tool_use → 最终答案
            return extract_text(response.content)

    return "达到最大轮数。"


# ── 入口 ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("🚀 Module 04: Tool Calling 从零")
    print("=" * 60)

    # 演示 1：手动循环
    print("\n📌 演示 1：手动 Tool Calling 循环")
    print("模型自主选择调用什么工具")
    result = manual_tool_loop("北京今天天气怎么样？")
    print(f"\n最终答案: {result}")
