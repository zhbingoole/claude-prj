# AI from Scratch — 从底层构建理解 AI Agent 的学习项目

一个渐进式的 Python 学习项目，通过"剥洋葱"的方式理解 LLM API、
Tool Calling、Agent 循环和 LangChain 框架。

## 学习路径

1. **Phase 1: 底层原理 (Module 01-03)** — 从 HTTP 到 SDK
2. **Phase 2: 手写原语 (Module 04-06)** — 理解框架在抽象什么
3. **Phase 3: Agent 构建 (Module 07-10)** — 从零实现到框架对比

## 前置条件

- Python >= 3.12
- Anthropic API Key（通过 `ANTHROPIC_API_KEY` 环境变量设置）

## 快速开始

```bash
# 复制环境变量模板
cp .env.example .env
# 编辑 .env 填入你的 API Key

# 安装依赖
uv sync --dev

# 启动 Jupyter Lab
uv run jupyter lab
```

## 模块概览

| # | 模块 | 学完你将理解... |
|---|------|----------------|
| 01 | Raw HTTP | SDK 包装了什么：就是 POST 一个 JSON |
| 02 | Anthropic SDK | 类型安全、流式、多模型选择 |
| 03 | 多模态 & 流式 | SSE 原理、图片输入 |
| 04 | Tool Calling 从零 | **最核心**：Agent 的原子操作 |
| 05 | Prompt 工程库 | 模板、历史管理、持久化 |
| 06 | LangChain 解构 | Runnable、LCEL，它到底省了什么 |
| 07 | Agent 循环从零 | ReAct 模式：Think → Act → Observe |
| 08 | Agent 模式 | Router、多 Agent、Guardrails |
| 09 | 记忆与上下文 | 短时/长时记忆、向量检索 |
| 10 | LangChain Agent 对比 | 什么时候该用框架，什么时候不该 |

## 项目结构

```
├── notebooks/  ← Jupyter Notebooks（主学习材料）
├── src/        ← 配套 Python 脚本（可独立运行）
│   ├── common/ ← 共享工具（config、utils）
│   └── 01_* ~ 10_* / ← 每个模块的独立脚本
└── README.md
```

## 学习建议

- 按编号顺序阅读，不要跳过
- 在每个 notebook 里做练习部分
- 对比 `src/` 中的脚本和 notebook，看实现差异
- Module 04 是最关键的一课，值得花最多时间
