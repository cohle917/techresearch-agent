"""Keep the public web entry under the shared research execution controls."""

import asyncio

from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph

from research_assistant.graph import build_entry_graph


async def make_graph(config: RunnableConfig) -> CompiledStateGraph:
    """Let Agent Server install its saver while forcing public sources only."""
    del config
    return await asyncio.to_thread(build_entry_graph, "research")
