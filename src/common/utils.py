"""辅助工具：格式化输出、Token 估算等。"""

import json
from typing import Any


def pprint_message(msg: dict[str, Any]) -> None:
    """友好打印一条消息对象（支持 content 为 str 或 list）。"""
    role = msg.get("role", "?")
    content = msg.get("content", "")
    if isinstance(content, list):
        # content blocks (text / tool_use / tool_result / image)
        blocks = []
        for block in content:
            t = block.get("type", "?")
            if t == "text":
                text = block.get("text", "")[:120]
                blocks.append(f"[text] {text}")
            elif t == "tool_use":
                blocks.append(
                    f"[tool_use] {block.get('name', '?')} "
                    f"➜ {json.dumps(block.get('input', {}), ensure_ascii=False)}"
                )
            elif t == "tool_result":
                blocks.append(
                    f"[tool_result] {str(block.get('content', ''))[:100]}"
                )
            elif t == "image":
                blocks.append(f"[image] {block.get('source', {}).get('media_type', '?')}")
            else:
                blocks.append(f"[{t}] {str(block)[:80]}")
        content_str = "\n    ".join(blocks)
    else:
        content_str = str(content)[:300]

    print(f"[{role}]\n  {content_str}\n")


def pprint_response(response: Any) -> None:
    """友好打印 Anthropic Messages API 的响应对象。"""
    model = getattr(response, "model", "?")
    role = getattr(response, "role", "?")
    stop_reason = getattr(response, "stop_reason", "?")
    usage = getattr(response, "usage", None)
    if usage:
        inp = getattr(usage, "input_tokens", "?")
        out = getattr(usage, "output_tokens", "?")
    else:
        inp = out = "?"

    print(f"模型: {model}")
    print(f"角色: {role}  |  停止原因: {stop_reason}")
    print(f"Token: ↑{inp}  ↓{out}")

    content = getattr(response, "content", [])
    for block in content:
        if block.type == "text":
            print(f"\n--- 文本输出 ---\n{block.text}")
        elif block.type == "thinking":
            print(f"\n--- 思考 ---\n{block.thinking}")
        elif block.type == "tool_use":
            print(
                f"\n--- 工具调用: {block.name} ---\n"
                f"  ID: {block.id}\n"
                f"  输入: {json.dumps(block.input, ensure_ascii=False, indent=2)}"
            )


def extract_text(content_blocks: list[Any]) -> str:
    """从 content blocks 列表中提取所有文本（跳过 thinking 块）。"""
    texts = []
    for block in content_blocks:
        if getattr(block, "type", None) == "text":
            texts.append(block.text)
    return "\n".join(texts)


def count_tokens_approx(text: str) -> int:
    """粗略估算文本的 Token 数量（英文约 1 token/4 字符，中文约 1 token/2 字符）。"""
    en_chars = sum(1 for c in text if c.isascii())
    cn_chars = len(text) - en_chars
    return en_chars // 4 + cn_chars // 2 + 1
