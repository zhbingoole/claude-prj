# AI from Scratch 学习项目

## 项目说明
从底层构建理解 AI Agent 和 LangChain 的 Python 学习项目。
10 个模块按顺序学习。

## 环境
- Python 3.12, 包管理: uv
- API 通过 DeepSeek 代理（兼容 Anthropic Messages API）
- ALL_PROXY=socks://127.0.0.1:7897/ 需要在 httpx 客户端创建时清理

## 命令
- `uv run jupyter lab` — 启动 Jupyter
- `uv run python3 -m src.XX_*` — 运行模块脚本
- `uv add <package>` — 添加依赖
- `uv sync --dev` — 安装所有依赖

## 模块索引
1. notebooks/01_raw_http.ipynb + src/01_raw_http/
2. src/02_anthropic_sdk/
3. src/03_multimodal_and_streaming/
4. src/04_tool_calling_from_scratch/（最关键）
5. src/05_building_a_prompt_library/
6. src/06_what_langchain_adds/
7. src/07_agent_loop_from_scratch/
8. src/08_agent_patterns/
9. src/09_memory_and_context/
10. src/10_langchain_agents_compared/
