#!/usr/bin/env python3
"""Smoke-test driver for the AI-from-Scratch learning project.

Usage:
  uv run python3 .claude/skills/run-claude-prj/driver.py          # full smoke
  uv run python3 .claude/skills/run-claude-prj/driver.py --quick  # import-only
  uv run python3 .claude/skills/run-claude-prj/driver.py --module 04  # one module
"""

import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
MODULES = [
    ("01", "src.01_raw_http.raw_chat", "Raw HTTP"),
    ("02", "src.02_anthropic_sdk.sdk_basics", "Anthropic SDK"),
    ("03", "src.03_multimodal_and_streaming.streaming_demo", "Multimodal & Streaming"),
    ("04", "src.04_tool_calling_from_scratch.manual_tool_loop", "Tool Calling"),
    ("05", "src.05_building_a_prompt_library.chat_history", "Prompt Library"),
    ("06", "src.06_what_langchain_adds.lcel_vs_manual", "LangChain Intro"),
    ("07", "src.07_agent_loop_from_scratch.simple_agent", "Agent Loop"),
    ("08", "src.08_agent_patterns.agent_patterns", "Agent Patterns"),
    ("09", "src.09_memory_and_context.memory_manager", "Memory & Context"),
    ("10", "src.10_langchain_agents_compared.our_agent_vs_langchain", "LangChain Compared"),
]

RED = "\033[91m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RESET = "\033[0m"


def ok(msg: str) -> None:
    print(f"{GREEN}✅{RESET} {msg}")


def fail(msg: str) -> None:
    print(f"{RED}❌{RESET} {msg}")


def warn(msg: str) -> None:
    print(f"{YELLOW}⚠️{RESET} {msg}")


def run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    """Run a command inside the project root, cleaning SOCKS proxy env vars."""
    env = os.environ.copy()
    env.pop("ALL_PROXY", None)
    env.pop("all_proxy", None)
    env["PYTHONWARNINGS"] = "ignore"
    return subprocess.run(
        cmd, cwd=str(PROJECT_ROOT), env=env,
        capture_output=True, text=True, **kwargs,
    )


def check_prereqs() -> bool:
    """Verify Python and uv are available."""
    print("── 前置条件检查 ──")
    all_ok = True

    r = subprocess.run(["python3", "--version"], capture_output=True, text=True)
    if r.returncode == 0:
        ok(f"Python: {r.stdout.strip()}")
    else:
        fail("python3 未找到")
        all_ok = False

    r = subprocess.run(["uv", "--version"], capture_output=True, text=True)
    if r.returncode == 0:
        ok(f"uv: {r.stdout.strip()}")
    else:
        fail("uv 未找到")
        all_ok = False

    return all_ok


def check_env() -> bool:
    """Verify .env exists with API key."""
    env_file = PROJECT_ROOT / ".env"
    if env_file.exists():
        ok(f".env 文件存在")
        content = env_file.read_text()
        if "ANTHROPIC_API_KEY" in content or "ANTHROPIC_AUTH_TOKEN" in content:
            ok("API Key 已配置")
            return True
    fail(".env 文件缺失或未配置 API Key")
    warn("复制 .env.example 并填入 API Key:  cp .env.example .env")
    return False


def install_deps() -> bool:
    """Run uv sync --dev."""
    print("\n── 安装依赖 ──")
    r = run(["uv", "sync", "--dev"])
    if r.returncode == 0:
        ok("依赖安装完成")
        return True
    fail(f"依赖安装失败:\n{r.stderr}")
    return False


def check_imports() -> bool:
    """Verify all 10 modules can be imported without error.

    Uses importlib because Python package dirs like "01_raw_http" start
    with digits and can't be used in a direct `import` statement, but
    are valid when loaded via importlib.import_module().
    """
    print("\n── 模块导入检查 ──")
    all_ok = True
    for num, mod_path, label in MODULES:
        r = run(["python3", "-c", f"import importlib; importlib.import_module('{mod_path}')"])
        if r.returncode == 0:
            ok(f"Module {num}: {label}")
        else:
            fail(f"Module {num}: {label} — {r.stderr.strip()}")
            all_ok = False
            all_ok = False
    return all_ok


def check_api() -> bool:
    """Quick API smoke test."""
    print("\n── API 连通性检查 ──")
    script = """
import os
for v in ('all_proxy','ALL_PROXY'): os.environ.pop(v,None)
from src.common.config import get_client
from src.common.utils import extract_text
c = get_client()
r = c.messages.create(model='claude-sonnet-4-20250514',max_tokens=10,
    messages=[{'role':'user','content':'say OK'}])
print(extract_text(r.content))
"""
    r = run(["python3", "-c", script], timeout=30)
    if r.returncode == 0 and "OK" in r.stdout:
        ok(f"API 调用成功 → {r.stdout.strip()}")
        return True
    fail(f"API 调用失败: {r.stderr.strip()}")
    return False


def run_module(num: str) -> bool:
    """Run the __main__ block of a specific module via runpy."""
    for n, mod_path, label in MODULES:
        if n == num:
            print(f"\n── 运行 Module {num}: {label} ──")
            r = run(["python3", "-c",
                     f"import runpy; runpy.run_module('{mod_path}', run_name='__main__')"],
                    timeout=60)
            print(r.stdout)
            if r.stderr:
                warn(f"stderr: {r.stderr[-300:]}")
            ok("运行完成") if r.returncode == 0 else fail("运行失败")
            return r.returncode == 0
    fail(f"模块 {num} 不存在")
    return False


def run_notebooks() -> bool:
    """Verify Jupyter Lab is installed (notebooks are manual)."""
    print("\n── Jupyter Notebooks ──")
    r = run(["python3", "-c", "import jupyterlab"], timeout=10)
    if r.returncode == 0:
        ok("Jupyter Lab 已安装")
        print("  启动: uv run jupyter lab")
        print("  然后浏览器打开 notebooks/01_raw_http.ipynb")
        return True
    fail("Jupyter Lab 未安装，运行: uv sync --dev")
    return False


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description="AI-from-Scratch 项目 smoke test")
    parser.add_argument("--quick", action="store_true", help="仅导入检查")
    parser.add_argument("--module", type=str, metavar="NN", help="运行指定模块 (01-10)")
    parser.add_argument("--skip-api", action="store_true", help="跳过 API 连通性检查")
    args = parser.parse_args()

    os.chdir(str(PROJECT_ROOT))
    print(f"🧪 AI-from-Scratch Smoke Test ({PROJECT_ROOT.name})\n")

    if not check_prereqs():
        return 1
    if not check_env():
        return 1

    if args.module:
        ok_imports = check_imports()
        ok_mod = run_module(args.module)
        return 0 if (ok_imports and ok_mod) else 1

    if args.quick:
        ok_imports = check_imports()
        return 0 if ok_imports else 1

    if not install_deps():
        return 1
    if not check_imports():
        return 1
    if not args.skip_api:
        check_api()  # non-fatal — API key may be rate-limited
    run_notebooks()

    print(f"\n{'='*50}")
    ok("Smoke test 完成")
    return 0


if __name__ == "__main__":
    sys.exit(main())
