"""A scripted chat model for offline demos and tests.

It replays a fixed list of AIMessages, one per call, so agents built with
LangChain or LangGraph can run without an API key. Swap it for a real model
(see common/models.py) when you want real reasoning.
"""
from typing import Any, List, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class ScriptedChatModel(BaseChatModel):
    responses: List[AIMessage]
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        # Tools are already decided by the script, so binding is a no-op.
        return self

    def _generate(self, messages: List[BaseMessage], stop: Optional[List[str]] = None,
                  run_manager: Any = None, **kwargs: Any) -> ChatResult:
        if self.calls >= len(self.responses):
            raise RuntimeError("ScriptedChatModel ran out of scripted responses")
        message = self.responses[self.calls]
        self.calls += 1
        return ChatResult(generations=[ChatGeneration(message=message)])