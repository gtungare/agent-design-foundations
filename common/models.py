"""Pick a real model when one is configured, otherwise None (demos fall back to scripts).

Set AGENT_MODEL to any model string supported by langchain's init_chat_model,
in the form "provider:model-name", and install the matching provider package
and API key.
"""
import os


def real_model_or_none():
    name = os.getenv("AGENT_MODEL")
    if not name:
        return None
    from langchain.chat_models import init_chat_model
    return init_chat_model(name)