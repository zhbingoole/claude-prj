"""Module 06: LangChain 解构 —— 它到底做了啥？

目标：对比 Module 05 的手写代码和 LangChain 等价实现。

关键概念：
1. Runnable —— LangChain 的核心抽象，有 .invoke() / .stream() / .batch()
2. LCEL (LangChain Expression Language) —— 用 | 连接组件
3. ChatPromptTemplate —— 我们的 PromptTemplate 的框架版
4. ChatAnthropic —— 我们的 get_client() 的框架版

学完你就会理解 LangChain 的本质：一套标准化接口的集合。
"""

# ── 1. LangChain 版本 ────────────────────────────────────────────

from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableSequence

# ── 2. 手写版本（对比用） ─────────────────────────────────────────

from src.common.config import get_client
from src.common.utils import extract_text


# ── 3. 对比 —— Prompt Template ───────────────────────────────────


def manual_prompt_template():
    """Module 05 风格的手写模板。"""
    from src.common.config import get_client
    template = "你是一个 {role}。用 {style} 的风格回答。"
    prompt = template.format(role="AI 导师", style="简洁明了")
    print(f"📝 手写模板: {prompt}")

    client = get_client()
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=100,
        messages=[{"role": "user", "content": prompt + "\n" + "什么是 Python 装饰器？"}],
    )
    return extract_text(response.content)


def langchain_prompt_template():
    """LangChain ChatPromptTemplate 版本。"""
    template = ChatPromptTemplate.from_messages([
        ("system", "你是一个 {role}。用 {style} 的风格回答。"),
        ("human", "{question}"),
    ])
    prompt = template.invoke({
        "role": "AI 导师",
        "style": "简洁明了",
        "question": "什么是 Python 装饰器？",
    })
    print(f"📝 LangChain 模板: {prompt}")

    # 用 LangChain 的 ChatAnthropic
    llm = ChatAnthropic(
        model="claude-sonnet-4-20250514",
        max_tokens=100,
    )
    response = llm.invoke(prompt)
    return response.content


def compare_templates():
    """对比：手写模板 vs LangChain 模板。

    LangChain 带给我们的：
    ✅ 自动拆解 prompts 为 system/human 消息
    ✅ 类型安全（ChatPromptTemplate 有 IDE 补全）
    ✅ 可组合（可以通过 | 连接）
    ❌ 更多层抽象，调试更困难
    """
    print("📌 Prompt Template 对比\n")

    result1 = manual_prompt_template()
    print(f"\n{'='*40}\n")

    result2 = langchain_prompt_template()
    print(f"\n结果对比:")
    print(f"  手写: {result1[:80]}...")
    print(f"  LC:   {result2[:80]}...")


# ── 4. 手写 Runnable ─────────────────────────────────────────────
#
# LangChain 的 Runnable 核心接口：

class MyRunnable:
    """模仿 LangChain Runnable 的简易实现。"""

    def invoke(self, input_data):
        raise NotImplementedError

    def __or__(self, other):
        """实现 A | B 语法。"""
        return RunnableSequence(first=self, second=other)


class RunnableSequence:
    """两个 Runnable 的串联：A | B 等价于 B(A(x))。"""

    def __init__(self, first, second):
        self.first = first
        self.second = second

    def invoke(self, input_data):
        result = self.first.invoke(input_data)
        return self.second.invoke(result)


# ── 5. 对比 —— Agent 循环 ────────────────────────────────────────


def manual_agent_loop(user_query: str) -> str:
    """Module 04 风格的手写 agent loop。"""
    client = get_client()
    tools = [
        {
            "name": "calculator",
            "description": "数学计算",
            "input_schema": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "表达式"}
                },
                "required": ["expression"],
            },
        },
    ]

    messages = [{"role": "user", "content": user_query}]
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=500,
        messages=messages,
        tools=tools,
    )

    # 手动处理 tool_use
    for block in response.content:
        if block.type == "tool_use":
            result = eval(block.input["expression"])
            messages.append({
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": block.id, "content": str(result)}],
            })
            response = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=500,
                messages=messages,
            )

    return extract_text(response.content)


# ── 入口 ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("🚀 Module 06: LangChain 解构\n")

    print("=" * 50)
    print("1️⃣ Prompt Template 对比")
    compare_templates()

    print("\n" + "=" * 50)
    print("2️⃣ Runnable 机制说明")
    print("""
    LangChain 的 Runnable 核心设计：

    prompt = ChatPromptTemplate.from_messages([...])
    llm = ChatAnthropic(model=...)
    chain = prompt | llm   # ← LCEL 语法

    chain.invoke({"role": "AI", "question": "你好"})
    # 等价于：
    # 1. prompt.invoke({"role": "AI", "question": "你好"}) → PromptValue
    # 2. llm.invoke(PromptValue) → AIMessage

    我们的 MyRunnable 实现了同样的模式：
    MyRunnable() | MyRunnable() → RunnableSequence
    """)

    print("=" * 50)
    print("3️⃣ 手写 Agent Loop（对比 LangGraph）")
    result = manual_agent_loop("计算 1234 * 5678 等于多少")
    print(f"\n结果: {result}")
