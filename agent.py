"""Expose the legacy web research name through the controlled research graph."""

from knowledge_agent.config import Settings
from research_agent.entry import make_graph
from research_assistant.graph import build_default_graph
from research_assistant.runtime import ExecutionControl

settings = Settings.from_env()
control = ExecutionControl(
    settings.data_dir,
    entry="research",
    model_name=settings.deepseek_model,
)
agent = build_default_graph(settings, control=control)

__all__ = ["agent", "make_graph"]
