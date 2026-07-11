"""Module 02: Anthropic SDK — 用 Python 包优雅调用 LLM

目标：对比 Module 01 的 Raw HTTP，理解 SDK 帮我们省了什么。

关键对比：
  - Raw HTTP: 手动构建 headers、body、解析 JSON
  - SDK: 一个函数调用、类型安全、自动重试、连接池管理
"""

from src.common.config import get_client
from src.common.utils import extract_text, pprint_response


def basic_chat(user_message: str) -> str:
    """最基本的 SDK 调用 —— 一句话完成请求。

    SDK 省掉了哪些步骤（对比 Module 01）：
      1. ✅ 无需手动构建 headers
      2. ✅ 无需序列化/反序列化 JSON
      3. ✅ 自动管理连接池（httpx session 复用）
      4. ✅ 类型安全：response.content[0].text 有 IDE 补全
      5. ✅ 自动重试（网络错误时）
    """
    client = get_client()
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=200,
        messages=[{"role": "user", "content": user_message}],
    )
    return extract_text(response.content)


def chat_with_system(
    user_message: str,
    system_prompt: str = "你是一个友好的助手。",
) -> str:
    """带 system prompt 的调用。

    system prompt 用于设定 AI 的角色和行为方式。
    它不在 messages 数组中，而是独立的参数。
    """
    client = get_client()
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        system=system_prompt,
        max_tokens=200,
        messages=[{"role": "user", "content": user_message}],
    )
    return extract_text(response.content)


def chat_with_params(
    user_message: str,
    temperature: float = 1.0,
    top_p: float = 1.0,
    max_tokens: int = 200,
) -> tuple[str, dict]:
    """探索生成参数的影响。

    temperature (0-1):   越高越随机，越低越确定
    top_p (0-1):         核采样，只考虑概率前 top_p 的 token
    max_tokens:          最大输出长度（控制成本）
    """
    client = get_client()
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        messages=[{"role": "user", "content": user_message}],
    )
    usage = {"input_tokens": response.usage.input_tokens,
             "output_tokens": response.usage.output_tokens}
    return extract_text(response.content), usage


def compare_models(user_message: str) -> None:
    """用同一提示词测试不同模型，对比效果和成本。

    🔑 这里的 model 名是 Anthropic 官方 ID。
       你的环境可能通过 ANTHROPIC_BASE_URL 代理到其他模型。
    """
    models = [
        "claude-haiku-3-5-20250521",       # 快速廉价
        "claude-sonnet-4-20250514",       # 平衡
    ]

    for model in models:
        print(f"\n{'='*50}")
        print(f"📦 模型: {model}")
        print(f"{'='*50}")

        client = get_client()
        response = client.messages.create(
            model=model,
            max_tokens=200,
            messages=[{"role": "user", "content": user_message}],
        )

        pprint_response(response)
        print()


def multi_turn_chat() -> None:
    """多轮对话 —— 手动维护消息历史。"""
    client = get_client()
    messages = []

    turns = [
        "你好！我叫小明。",
        "我最近在学习 AI 编程。",
        "你能给我一个学习建议吗？",
    ]

    for turn in turns:
        messages.append({"role": "user", "content": turn})
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=200,
            messages=messages,
        )
        reply = extract_text(response.content)
        messages.append({"role": "assistant", "content": reply})
        print(f"👤 {turn}")
        print(f"🤖 {reply}\n")


# ── 入口 ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("🚀 Module 02: Anthropic SDK 基础\n")

    # 1. 最基本调用
    print("=" * 50)
    print("1️⃣ 基本调用")
    reply = basic_chat("用一句话解释什么是 AI Agent。")
    print(f"回复: {reply}\n")

    # 2. System Prompt
    print("=" * 50)
    print("2️⃣ System Prompt 影响")
    reply_friendly = chat_with_system("推荐一本书。", "你是一个幽默的助手。")
    reply_serious = chat_with_system("推荐一本书。", "你是一个严肃的学者。")
    print(f"😊 幽默助手: {reply_friendly}")
    print(f"🎓 严肃学者: {reply_serious}\n")

    # 3. 参数影响
    print("=" * 50)
    print("3️⃣ Temperature 对比 (高 vs 低)")
    creative, usage = chat_with_params(
        "写一句关于 AI 的诗。", temperature=0.9)
    precise, _ = chat_with_params(
        "写一句关于 AI 的诗。", temperature=0.1)
    print(f"🎨 高随机(t=0.9): {creative}")
    print(f"📐 低随机(t=0.1): {precise}")
    print(f"Token: ↑{usage['input_tokens']}  ↓{usage['output_tokens']}\n")

    # 4. 多轮对话
    print("=" * 50)
    print("4️⃣ 多轮对话（模型记住上下文）")
    multi_turn_chat()
