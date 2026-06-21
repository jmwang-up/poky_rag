"""
RAG question-answering pipeline.

Retrieves relevant context from the vector store, then calls an LLM
(OpenAI- or Anthropic-compatible API) to generate the final answer.
"""

import logging
from .retriever import Retriever
from .loader import Document

logger = logging.getLogger(__name__)

DEFAULT_SYSTEM_PROMPT = """你是一个基于 Yocto Project (poky) 知识库的问答助手。

请根据提供的上下文信息回答用户问题。要求：
1. 如果上下文不足以回答问题，请直接说不知道，不要编造
2. 引用信息来源（文件名）
3. 涉及代码或配置时使用 markdown 代码块
4. 使用中文回答"""


# ---------------------------------------------------------------------------
# QA Pipeline
# ---------------------------------------------------------------------------

class QAPipeline:
    """End-to-end RAG pipeline: retrieve → augment → generate."""

    def __init__(
        self,
        retriever: Retriever,
        llm_config: dict | None = None,
        system_prompt: str | None = None,
    ):
        self.retriever = retriever
        self.llm_config = llm_config or {}
        self.system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def ask(
        self,
        question: str,
        k: int | None = None,
        filter_dict: dict | None = None,
        temperature: float | None = None,
    ) -> str:
        """Ask a question and return the LLM's answer.

        Steps:
            1. Retrieve relevant chunks from the vector store.
            2. Format context with source citations.
            3. Call LLM with context + question.
        """
        results = self.retriever.retrieve(
            query=question, k=k, filter_dict=filter_dict,
        )
        if not results:
            return "未找到相关文档，请尝试换个问法或放宽搜索条件。"

        context = self._format_context(results)
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user",   "content": f"## 上下文信息\n\n{context}\n\n## 问题\n\n{question}"},
        ]
        return self._call_llm(messages, temperature or self.llm_config.get("temperature", 0.3))

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _format_context(results: list[tuple[Document, float]]) -> str:
        sections = []
        for i, (doc, score) in enumerate(results, 1):
            src = doc.metadata.get("source_file", "?")
            ttl = doc.metadata.get("title", "")
            header = f"[{i}] (来源: {src}"
            if ttl:
                header += f", 标题: {ttl}"
            header += f", 相关度: {score:.3f})"

            text = doc.text.strip()
            if len(text) > 4000:
                text = text[:4000] + "\n… (truncated)"
            sections.append(f"{header}\n```\n{text}\n```")
        return "\n\n".join(sections)

    def _call_llm(self, messages: list[dict], temperature: float) -> str:
        provider = self.llm_config.get("provider", "openai")
        if provider == "openai":
            return self._call_openai(messages, temperature)
        if provider == "anthropic":
            return self._call_anthropic(messages, temperature)
        return f"不支持的 LLM provider: {provider}"

    def _call_openai(self, messages, temperature) -> str:
        import httpx
        cfg = self.llm_config
        key = cfg.get("api_key", "")
        if not key:
            return "错误: 未配置 OpenAI API Key（在 config.yaml 中设置或设置环境变量）"

        body = {
            "model": cfg.get("model", "gpt-4o-mini"),
            "messages": messages,
            "temperature": temperature,
        }
        base = cfg.get("api_base", "https://api.openai.com/v1").rstrip("/")

        try:
            resp = httpx.post(
                f"{base}/chat/completions",
                headers={"Authorization": f"Bearer {key}",
                         "Content-Type": "application/json"},
                json=body,
                timeout=120,
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
        except Exception as e:
            logger.error("OpenAI call failed: %s", e)
            return f"LLM 调用失败: {e}"

    def _call_anthropic(self, messages, temperature) -> str:
        import httpx
        cfg = self.llm_config
        key = cfg.get("api_key", "")
        if not key:
            return "错误: 未配置 Anthropic API Key"

        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        msgs = [{"role": m["role"], "content": m["content"]}
                for m in messages if m["role"] != "system"]

        body = {
            "model": cfg.get("model", "claude-sonnet-4-6"),
            "system": system,
            "messages": msgs,
            "max_tokens": 4096,
            "temperature": temperature,
        }
        try:
            resp = httpx.post(
                "https://api.anthropic.com/v1/messages",
                headers={"x-api-key": key, "anthropic-version": "2023-06-01",
                         "content-type": "application/json"},
                json=body,
                timeout=120,
            )
            resp.raise_for_status()
            return resp.json()["content"][0]["text"]
        except Exception as e:
            logger.error("Anthropic call failed: %s", e)
            return f"LLM 调用失败: {e}"
