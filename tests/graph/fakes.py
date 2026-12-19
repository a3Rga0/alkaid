"""Shared fake models for graph-level tests (pytest inserts this directory
on sys.path, so test modules import it as a plain module)."""

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel


class FakeToolCallingModel(FakeMessagesListChatModel):
    """Accepts bind_tools as a no-op and returns itself, like a bound model."""

    def bind_tools(self, tools, **kwargs):  # tools are ignored: the script drives responses
        return self
