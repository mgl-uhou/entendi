"""Dobles de teste reutilizáveis pela suíte do app core."""

from __future__ import annotations


class FakeLlama:
    """Mock leve de `llama_cpp.Llama` para testes sem pesos GGUF."""

    def __init__(self, response_content: str, **kwargs) -> None:
        self.init_kwargs = kwargs
        self.response_content = response_content
        self.calls: list[dict] = []
        self.closed = False

    def create_chat_completion(
        self,
        messages,
        response_format=None,
        temperature=0.2,
        max_tokens=None,
    ):
        self.calls.append(
            {
                "messages": messages,
                "response_format": response_format,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        return {
            "choices": [{"message": {"content": self.response_content}}],
            "usage": {
                "prompt_tokens": 120,
                "completion_tokens": 60,
                "total_tokens": 180,
            },
        }

    def close(self) -> None:
        self.closed = True
