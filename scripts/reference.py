"""Compare the shared response fields from the local HTTP fixtures."""
import json
import sys
from importlib.metadata import version

import litellm

base = sys.argv[1]
defaults = dict(api_key="fixture", messages=[dict(role="user", content="Hello")],
                temperature=0, max_tokens=12, num_retries=0, timeout=10)


def chat(model, root="/v1", **kwargs):
    return litellm.completion(model=model, api_base=base + root, **defaults, **kwargs)


def summary(result):
    choice = result.choices[0]
    return [choice.message.content, choice.finish_reason,
            result.usage.prompt_tokens, result.usage.completion_tokens]


results = {}
for provider, root in [("openai", "/v1"), ("anthropic", ""), ("gemini", "/v1beta"), ("ollama_chat", "")]:
    results[provider] = summary(chat(provider + "/demo", root))

chunks = list(chat("openai/demo", stream=True, stream_options={"include_usage": True}))
results["stream"] = summary(litellm.stream_chunk_builder(chunks, messages=defaults["messages"]))
call = chat("openai/tools").choices[0].message.tool_calls[0].function
results["tool"] = {"name": call.name, "arguments": call.arguments}
vectors = litellm.embedding(model="openai/vector", input=["a", "b"], api_base=base + "/v1",
                            api_key="fixture", encoding_format="float", num_retries=0)
results["vectors"] = [item["embedding"] for item in vectors.data]
try:
    chat("openai/busy")
except litellm.RateLimitError as error:
    results["error"] = [error.status_code, type(error).__name__]

print(json.dumps({"version": version("litellm-core"), "results": results}))
