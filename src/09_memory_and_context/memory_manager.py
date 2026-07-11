"""Module 09: 记忆与上下文管理

目标：理解 Agent 的三种记忆系统。

1. 短时记忆（Short-term）: 当前对话窗口
2. 工作记忆（Working）: Agent 的推理暂存区
3. 长时记忆（Long-term）: 向量检索 + 持久化

核心洞察：LLM 本身没有记忆——记忆是你塞进上下文的文本。
"""

import json
import sqlite3
from typing import Any

from src.common.config import get_client
from src.common.utils import extract_text


# ── 1. 短时记忆 —— 滑动窗口 ─────────────────────────────────────


class ShortTermMemory:
    """短时记忆：保留最近 N 轮对话。"""

    def __init__(self, max_turns: int = 5):
        self.messages: list[dict] = []
        self.max_turns = max_turns

    def add(self, role: str, content: str | list) -> None:
        self.messages.append({"role": role, "content": content})
        # 滑动窗口裁剪
        if len(self.messages) > self.max_turns * 2:
            self.messages = self.messages[-(self.max_turns * 2):]

    def get(self) -> list[dict]:
        return self.messages

    def token_count(self) -> int:
        return sum(len(str(m.get("content", ""))) // 2 for m in self.messages)


# ── 2. 长时记忆 —— SQLite + 关键词匹配 ──────────────────────────

MEMORY_DB = "/tmp/agent_memory.db"


class LongTermMemory:
    """长时记忆：存储和检索关键信息。

    使用 SQLite 实现简单持久化（生产环境应用向量数据库）。
    """

    def __init__(self):
        self.conn = sqlite3.connect(MEMORY_DB)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                key TEXT,
                value TEXT,
                created_at TEXT DEFAULT (datetime('now'))
            )
        """)
        self.conn.commit()

    def remember(self, key: str, value: str) -> None:
        """存储一个记忆。"""
        self.conn.execute(
            "INSERT INTO memories (key, value) VALUES (?, ?)",
            (key.lower(), value),
        )
        self.conn.commit()
        print(f"💾 记住: {key} → {value[:50]}")

    def recall(self, query: str) -> list[str]:
        """检索相关记忆（关键词匹配）。"""
        keywords = query.lower().split()
        results = []
        for kw in keywords:
            cursor = self.conn.execute(
                "SELECT value FROM memories WHERE key LIKE ? OR value LIKE ?",
                (f"%{kw}%", f"%{kw}%"),
            )
            for row in cursor.fetchall():
                if row[0] not in results:
                    results.append(row[0])
        return results

    def forget(self, key: str) -> None:
        """删除指定记忆。"""
        self.conn.execute("DELETE FROM memories WHERE key = ?", (key.lower(),))
        self.conn.commit()

    def close(self):
        self.conn.close()


# ── 3. 带记忆的 Agent ───────────────────────────────────────────


class AgentWithMemory:
    """结合短时和长时记忆的 Agent。"""

    def __init__(self):
        self.client = get_client()
        self.short_term = ShortTermMemory()
        self.long_term = LongTermMemory()

    def run(self, user_query: str) -> str:
        """带记忆的 Agent 调用。

        流程：
        1. 从长时记忆检索相关背景
        2. 注入上下文到 system prompt
        3. 正常调用 LLM
        4. 提取关键信息存回长时记忆
        """
        # 检索相关记忆
        memories = self.long_term.recall(user_query)
        memory_context = ""
        if memories:
            memory_context = "相关记忆:\n" + "\n".join(f"- {m}" for m in memories)

        # 构建 system prompt
        system = f"你是一个有帮助的 AI 助手。\n{memory_context}" if memory_context else "你是一个有帮助的 AI 助手。"

        # 正常调用
        self.short_term.add("user", user_query)
        response = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            system=system,
            max_tokens=300,
            messages=self.short_term.get(),
        )
        reply = extract_text(response.content)
        self.short_term.add("assistant", reply)

        print(f"👤 {user_query}")
        print(f"🤖 {reply[:120]}...")
        if memories:
            print(f"📖 用到的记忆: {memories}")

        # 提取关键信息并存储
        self._extract_and_store(user_query, reply)

        return reply

    def _extract_and_store(self, query: str, reply: str):
        """从对话中提取关键信息存入长时记忆。"""
        client = get_client()
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=200,
            messages=[
                {"role": "user", "content": f"""
从以下对话中提取关键信息（用户说了什么重要的个人相关信息），
以 JSON 格式输出：{{"facts": [["key", "value"], ...]}}

用户: {query}
AI: {reply}
"""},
            ],
        )
        text = extract_text(response.content)
        try:
            data = json.loads(text)
            for key, value in data.get("facts", []):
                self.long_term.remember(key, str(value))
        except (json.JSONDecodeError, TypeError):
            pass  # 提取失败不影响主流程

    def close(self):
        self.long_term.close()


# ── 演示 ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("🚀 Module 09: 记忆与上下文管理\n")

    print("=" * 50)
    print("演示：带记忆的 Agent")
    agent = AgentWithMemory()

    # 第一轮对话
    agent.run("你好，我叫张三，我是一名 Python 开发者。")
    print()

    # 第二轮，看看 agent 是否"记住"了
    agent.run("我叫什么名字？")
    print()

    # 第三轮
    agent.run("我是做什么的？")
    print()

    print("\n📊 短时记忆统计:")
    print(f"  消息数: {len(agent.short_term.get())}")
    print(f"  Token: ~{agent.short_term.token_count()}")

    agent.close()
