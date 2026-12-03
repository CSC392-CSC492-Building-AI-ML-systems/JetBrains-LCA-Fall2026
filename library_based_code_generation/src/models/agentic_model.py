"""An API-search planner followed by the regular LBCG code generator."""

import os

from openai import OpenAI

from .api_planner import plan_apis
from .rag_model import RAGModel, TogetherRAGModel


def agentic_run_name(provider, planner_model, max_searches, search_k, rag_name):
    planner = planner_model.replace("/", "--").replace("\\", "--").replace(":", "-")
    return f"agentic/{provider}/{planner}_s{max_searches}_k{search_k}/{rag_name}"


class _AgenticMixin:
    def __init__(self, model_name, *, planner_model=None, max_searches=3, search_k=10, **rag_options):
        if max_searches < 1 or search_k < 1:
            raise ValueError("max_searches and search_k must be positive")
        super().__init__(model_name, **rag_options)
        self.planner_model = planner_model or model_name
        self.max_searches = max_searches
        self.search_k = search_k

    def _planner_chat(self, messages):
        response = self.client.chat.completions.create(
            model=self.planner_model, messages=messages, temperature=0.0, max_tokens=512,
            **self._chat_options(self.planner_model),
        )
        usage = response.usage
        tokens = {"input_tokens": usage.prompt_tokens, "output_tokens": usage.completion_tokens} if usage else {}
        return response.choices[0].message.content, tokens

    def _chat_options(self, model_name):
        return {}

    def _refine_apis(self, instruction, retriever, selected):
        if not retriever.apis:
            self.last_agent = {"status": "empty_inventory", "turns": []}
            return selected

        def search(query):
            return self._pack_apis(retriever.top_k(query, self.search_k))

        additions, self.last_agent = plan_apis(instruction, selected, search, self._planner_chat, self.max_searches)
        final = self._pack_apis(dict.fromkeys(selected + additions))
        self.last_agent["added_apis"] = [api for api in final if api not in selected]
        self.last_retrieval.update(selected_apis=final, evidence_bytes=len(", ".join(final).encode("utf-8")))
        return final

    def name(self):
        return agentic_run_name(self.provider, self.planner_model, self.max_searches, self.search_k, super().name())

    def config(self):
        return {
            **super().config(),
            "provider": self.provider,
            "planner": self.planner_model,
            "agent_max_searches": self.max_searches,
            "agent_search_k": self.search_k,
        }


class AgenticModel(_AgenticMixin, RAGModel):
    provider = "openai"


class _TogetherChatMixin:
    def _make_client(self):
        key = os.environ.get("TOGETHER_API_KEY")
        if not key:
            raise ValueError("Set TOGETHER_API_KEY before running the Together agent.")
        return OpenAI(api_key=key, base_url="https://api.together.ai/v1", timeout=90.0, max_retries=4)

    def _chat_options(self, model_name):
        if model_name == "Qwen/Qwen3.5-9B":
            return {"extra_body": {"reasoning": {"enabled": False}}}
        return {}


class TogetherAgenticModel(_TogetherChatMixin, _AgenticMixin, TogetherRAGModel):
    provider = "together"


class TogetherMatchedRAGModel(_TogetherChatMixin, TogetherRAGModel):
    """One-shot control using the agentic arm's Together transport and decoding."""
