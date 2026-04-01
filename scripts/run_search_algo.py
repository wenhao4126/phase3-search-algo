#!/usr/bin/env python3
"""Systemd entrypoint for phase3-search-algo."""

import asyncio
import os
import signal
import sys
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _resolve_module_path() -> str:
    env_path = os.getenv("SEARCH_ALGO_MODULE_PATH")
    if env_path and Path(env_path).exists():
        return env_path
    return str(BASE_DIR)


MODULE_PATH = _resolve_module_path()
if MODULE_PATH not in sys.path:
    sys.path.insert(0, MODULE_PATH)

from semantic_search_optimizer import KeywordMatcher, QueryExpander  # noqa: E402


async def run() -> None:
    interval = int(os.getenv("SEARCH_ALGO_HEALTHCHECK_INTERVAL", "300"))

    expander = QueryExpander()
    matcher = KeywordMatcher()

    loop = asyncio.get_running_loop()
    stop_event = asyncio.Event()

    def _stop() -> None:
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, _stop)

    while not stop_event.is_set():
        expanded = expander.expand("python database api")
        score = matcher.calculate_score(
            query="python database api",
            title="Python API 数据库优化实践",
            content="介绍 Python + SQL 的 API 优化方案",
            tags=["python", "api", "database", "优化"],
        )
        print(
            f"[{datetime.now().isoformat()}] search-algo health ok | "
            f"expanded={len(expanded)} score={score:.4f}"
        )

        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval)
        except TimeoutError:
            continue


if __name__ == "__main__":
    asyncio.run(run())
