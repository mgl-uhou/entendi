"""Dobles de teste reutilizáveis pela suíte do app core."""

from __future__ import annotations


class FakeLlama:
    """Mock leve de `llama_cpp.Llama` para testes sem pesos GGUF."""

    def __init__(self, response_content: str, **kwargs) -> None:
        self.init_kwargs = kwargs
        self.response_content = response_content
        self.calls: list[dict] = []
        self.closed = False

    def tokenize(self, data, add_bos=False, special=False):
        return list(range(60))

    def create_chat_completion(
        self,
        messages,
        response_format=None,
        temperature=0.2,
        max_tokens=None,
        stream=False,
        **kwargs,
    ):
        self.calls.append(
            {
                "messages": messages,
                "response_format": response_format,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        if stream:
            chunks = []
            text = self.response_content
            step = max(1, len(text) // 5)
            pieces = [text[i : i + step] for i in range(0, len(text), step)] or [""]
            for piece in pieces:
                chunks.append(
                    {"choices": [{"delta": {"content": piece}, "finish_reason": None}]}
                )
            chunks.append({"choices": [{"delta": {}, "finish_reason": "stop"}]})
            return iter(chunks)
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
