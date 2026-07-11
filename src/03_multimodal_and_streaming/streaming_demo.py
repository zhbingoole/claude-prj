"""Module 03: 流式与多模态

目标：理解 streaming 的内部机制、图片识别。

关键洞察：
- 非流式：一次返回完整响应 → 等待时间长
- 流式：逐块返回 → 用户看到实时效果
- 多模态：在 content 中传 image 类型块
"""

from src.common.config import get_client


def stream_response(user_message: str) -> None:
    """流式输出 —— 逐 token 显示。

    底层原理：SDK 使用 SSE (Server-Sent Events) 接收分块数据。
    每块是一个 delta，SDK 把它们组装成完整内容。

    对比 Module 01：如果用 httpx 手动实现，
    我们会收到一堆 "data: {...}\n\n" 格式的事件流。
    """
    client = get_client()

    print(f"👤 {user_message}")
    print("🤖 ", end="", flush=True)

    with client.messages.stream(
        model="claude-sonnet-4-20250514",
        max_tokens=500,
        messages=[{"role": "user", "content": user_message}],
    ) as stream:
        for text in stream.text_stream:
            print(text, end="", flush=True)

    print("\n")


def stream_with_thinking(user_message: str) -> None:
    """流式输出，同时显示思考过程。

    这个环境下的模型支持 thinking block，可以看到模型内部的推理链条。
    """
    client = get_client()

    print(f"👤 {user_message}")
    with client.messages.stream(
        model="claude-sonnet-4-20250514",
        max_tokens=500,
        messages=[{"role": "user", "content": user_message}],
    ) as stream:
        thinking = []
        text_parts = []
        for event in stream:
            if event.type == "content_block_delta" and event.delta.type == "thinking":
                thinking.append(event.delta.thinking)
            elif event.type == "content_block_delta" and event.delta.type == "text_delta":
                text_parts.append(event.delta.text)

    print(f"\n🧠 思考过程:\n{''.join(thinking)[:200]}...\n")
    print(f"📝 回复:\n{''.join(text_parts)}")


def batch_compare(user_message: str) -> None:
    """对比非流式和流式。

    非流式 = 等待全部完成 → 一次拿到
    流式 = 立刻开始显示 → 逐步完善

    对于长回复，流式体验好得多。
    """
    import time
    client = get_client()

    # 非流式
    start = time.time()
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=500,
        messages=[{"role": "user", "content": user_message}],
    )
    non_stream_time = time.time() - start
    text = response.content[0].text if not hasattr(response.content[0], "thinking") else \
        next((b.text for b in response.content if b.type == "text"), "?")

    print(f"⏱ 非流式: {non_stream_time:.2f}s")
    print(f"   输出长度: {len(text)} 字符\n")

    # 流式
    start = time.time()
    client2 = get_client()
    with client2.messages.stream(
        model="claude-sonnet-4-20250514",
        max_tokens=500,
        messages=[{"role": "user", "content": user_message}],
    ) as stream:
        collected = []
        for text in stream.text_stream:
            collected.append(text)
    stream_time = time.time() - start

    print(f"⏱ 流式: {stream_time:.2f}s")
    print(f"   输出长度: {len(''.join(collected))} 字符")
    print(f"⏱ 时间差异: {'流式更快' if stream_time < non_stream_time else '非流式更快'} "
          f"({abs(non_stream_time - stream_time):.2f}s)")


# ── 入口 ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("🚀 Module 03: 流式与多模态\n")

    # 1. 流式输出
    print("=" * 50)
    print("1️⃣ 流式输出（逐字显示）")
    stream_response("写一首关于编程的短诗，50字以内。")

    # 2. 显示思考过程
    print("=" * 50)
    print("2️⃣ 流式输出含思考过程")
    stream_with_thinking("简单的数学题：1+1=?")

    # 3. 性能对比
    print("=" * 50)
    print("3️⃣ 流式 vs 非流式 性能对比")
    batch_compare("用200字解释什么是机器学习。")
