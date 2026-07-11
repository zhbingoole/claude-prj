"""Module 05: Prompt 工程库 —— 模板、历史管理、持久化

目标：手写 LangChain 提供的核心原语：
1. 模板引擎（变量插值）
2. 对话历史管理
3. 对话持久化

对比 Module 06 的 LangChain 版本，理解框架的价值。
"""

import json
import os
from datetime import datetime, timezone
from typing import Any

from src.common.config import get_client
from src.common.utils import extract_text


# ── 1. 简易模板引擎 ──────────────────────────────────────────────


class PromptTemplate:
    """简易的提示词模板。

    用法:
        tpl = PromptTemplate("你好，我叫 {name}，我是做 {job} 的。")
        tpl.format(name="张三", job="前端开发")
        # → "你好，我叫 张三，我是做 前端开发 的。"
    """

    def __init__(self, template: str):
        self.template = template

    def format(self, **kwargs) -> str:
        return self.template.format(**kwargs)

    def partial(self, **kwargs):
        """部分填充，返回新模板。"""
        return PromptTemplate(self.template.format(**kwargs))


# ── 2. 对话历史管理 ──────────────────────────────────────────────


class ChatHistory:
    """管理多轮对话消息历史。

    关键职责：
    - 追加消息
    - 获取消息数组
    - Token 感知的截断（保留最近 N 条）
    - 持久化到 JSON 文件
    """

    def __init__(self, max_messages: int = 20):
        self.messages: list[dict[str, Any]] = []
        self.max_messages = max_messages

    def add_user(self, content: str) -> None:
        self.messages.append({"role": "user", "content": content})

    def add_assistant(self, content: str) -> None:
        self.messages.append({"role": "assistant", "content": content})

    def add_tool_call(self, name: str, input_data: dict, tool_id: str) -> None:
        self.messages.append({
            "role": "assistant",
            "content": [{
                "type": "tool_use",
                "id": tool_id,
                "name": name,
                "input": input_data,
            }],
        })

    def add_tool_result(self, tool_id: str, result: str) -> None:
        self.messages.append({
            "role": "user",
            "content": [{
                "type": "tool_result",
                "tool_use_id": tool_id,
                "content": result,
            }],
        })

    def get_messages(self) -> list[dict]:
        return self.messages

    def trim_to_last(self, n: int) -> None:
        """只保留最近 n 条消息（用于长对话控制）。"""
        if len(self.messages) > n:
            self.messages = self.messages[-n:]

    def count_tokens_approx(self) -> int:
        """粗略估算当前对话的总 token 数。"""
        total = 0
        for msg in self.messages:
            content = msg.get("content", "")
            if isinstance(content, str):
                total += len(content) // 2
            elif isinstance(content, list):
                for block in content:
                    text = block.get("text", "") or block.get("content", "")
                    if isinstance(text, str):
                        total += len(text) // 2
        return total

    def save(self, filepath: str) -> None:
        """保存对话到 JSON 文件。"""
        data = {
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "message_count": len(self.messages),
            "messages": self.messages,
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load(self, filepath: str) -> None:
        """从 JSON 文件恢复对话。"""
        with open(filepath, encoding="utf-8") as f:
            data = json.load(f)
        self.messages = data["messages"]


# ── 3. System Prompt 模板库 ──────────────────────────────────────


SYSTEM_PROMPTS = {
    "助手": "你是一个有用的 AI 助手。回答简洁准确。",
    "代码审查": "你是高级工程师。审查代码时指出：1)正确性 2)性能 3)可读性",
    "翻译": "你是资深翻译。准确传达原文含义，符合目标语言习惯。",
    "老师": "你是耐心的老师。用简单例子解释复杂概念。",
}

SYSTEM_PROMPT_TEMPLATE = PromptTemplate("""你是 {role}。

行为准则：
{guidelines}

输出格式：
{output_format}

额外要求：
{extra}
""")


def make_system_prompt(
    role: str,
    guidelines: str = "回答准确、简洁。",
    output_format: str = "自然语言。",
    extra: str = "无。",
) -> str:
    """使用模板引擎构建 system prompt。"""
    return SYSTEM_PROMPT_TEMPLATE.format(
        role=role,
        guidelines=guidelines,
        output_format=output_format,
        extra=extra,
    )


# ── 4. 演示 ──────────────────────────────────────────────────────


def demo_chat_history() -> None:
    """演示对话历史管理和持久化。"""
    client = get_client()
    chat = ChatHistory(max_messages=10)

    print("📝 开始对话...\n")

    turns = [
        "你好！我叫张三。",
        "我是做前端开发的。",
        "帮我推荐一个适合前端入门的 AI 项目。",
    ]

    for user_msg in turns:
        chat.add_user(user_msg)

        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=200,
            messages=chat.get_messages(),
        )
        reply = extract_text(response.content)
        chat.add_assistant(reply)

        print(f"👤 {user_msg}")
        print(f"🤖 {reply[:100]}...\n")

    print(f"📊 消息数: {len(chat.get_messages())}")
    print(f"📊 估算 token: ~{chat.count_tokens_approx()}")

    # 持久化
    save_path = "/tmp/chat_history_demo.json"
    chat.save(save_path)
    print(f"💾 已保存到 {save_path}")

    # 恢复
    restored = ChatHistory()
    restored.load(save_path)
    print(f"📂 恢复后消息数: {len(restored.get_messages())}")

    # 清理
    os.remove(save_path)


def demo_prompt_template() -> None:
    """演示模板引擎。"""
    print("📌 System Prompt 模板：\n")

    prompt = make_system_prompt(
        role="Python 导师",
        guidelines="用初学者能理解的方式解释。\n必须有代码示例。",
        output_format="先概念解释，再代码示例，最后练习。",
        extra="学员是前端转 AI 的开发者。",
    )
    print(prompt)

    # 用缓存的 system prompt 调一次 API
    client = get_client()
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        system=prompt,
        max_tokens=300,
        messages=[{"role": "user", "content": "什么是装饰器？"}],
    )
    print("\n🤖 模型回复:\n", extract_text(response.content))


# ── 入口 ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("🚀 Module 05: Prompt 工程库\n")

    print("=" * 50)
    print("演示 1：模板引擎")
    demo_prompt_template()

    print("\n" + "=" * 50)
    print("演示 2：对话历史管理")
    demo_chat_history()
