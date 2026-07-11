---
name: run-claude-prj
description: Run, smoke-test, and drive the AI-from-Scratch learning project. Use when asked to run, start, test, or verify this project.
---

# run-claude-prj

AI-from-Scratch 学习项目 —— 10 个模块从底层构建理解 Agent 和 LangChain。
通过 `driver.py` smoke-test 脚本驱动：检查环境 → 导入验证 → API 连通性 → 运行模块。

**所有路径相对于项目根目录。**

## 前置条件

```bash
sudo apt-get install -y python3 python3-venv
curl -LsSf https://astral.sh/uv/install.sh | sh
```

## 构建

```bash
cp .env.example .env   # 编辑 .env 填入 ANTHROPIC_API_KEY
uv sync --dev
```

## Run (agent path)

驱动脚本在 `.claude/skills/run-claude-prj/driver.py`：

```bash
# 完整 smoke test（跳过 API 调用）
uv run python3 .claude/skills/run-claude-prj/driver.py --skip-api

# 仅导入检查（最快，无需 API）
uv run python3 .claude/skills/run-claude-prj/driver.py --quick

# 运行指定模块的 __main__ demo
uv run python3 .claude/skills/run-claude-prj/driver.py --module 04

# 运行指定模块（含 API 连通性检查）
uv run python3 .claude/skills/run-claude-prj/driver.py --module 04 --skip-api
```

## Run (human path)

```bash
# 启动 Jupyter Lab 学习 notebooks
uv run jupyter lab
# 浏览器打开 → notebooks/01_raw_http.ipynb

# 直接运行模块脚本
uv run python3 -c "import runpy; runpy.run_module('src.04_tool_calling_from_scratch.manual_tool_loop', run_name='__main__')"
```

## Gotchas

- **包目录以数字开头**（如 `src/01_raw_http/`）：Python 的 `import` 语句不接受数字开头的标识符。必须用 `importlib.import_module()` 或 `runpy.run_module()` 导入。
- **SOCKS 代理冲突**：系统可能设置了 `ALL_PROXY=socks://127.0.0.1:7897/`，httpx 不支持 socks。`src/common/config.py` 的 `get_client()` 会自动清理；驱动脚本也会在做 `subprocess.run()` 时清理。
- **模型已弃用**：代码中的 `claude-sonnet-4-20250514` 已于 2026-06-15 EOL。因通过 DeepSeek 代理（`ANTHROPIC_BASE_URL`），实际路由到 `deepseek-v4-flash`，DeprecationWarning 可忽略。
- **thinking block**：代理模型会在 `response.content` 中返回 `thinking` 类型 block，需用 `extract_text()` 过滤（已内置在 `src/common/utils.py`）。

## Troubleshooting

| 症状 | 修复 |
|------|------|
| `httpx.UnsupportedProtocol: socks://` | `unset ALL_PROXY all_proxy` 或确保使用 `get_client()` |
| `EnvironmentError: 请在 .env 文件中设置` | `cp .env.example .env` 并填入 key |
| `ModuleNotFoundError: No module named 'anthropic'` | `uv sync --dev` |
| `ImportError: No module named 'src.01_raw_http'` | 从项目根目录运行，用 `importlib`/`runpy` 而非 `import` 语句 |
