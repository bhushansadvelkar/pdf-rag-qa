import json
from urllib.error import URLError
from urllib.request import Request, urlopen

from openai import OpenAI

from pdf_rag_qa.models import RetrievedChunk


SYSTEM_PROMPT = (
    "You are a document-grounded assistant. "
    "Answer only using the provided context. "
    "If the answer is not in context, say you do not know. "
    "Always cite source and page in the format [source p.X]."
)


def _format_context(chunks: list[RetrievedChunk]) -> str:
    sections: list[str] = []
    for chunk in chunks:
        sections.append(
            f"[{chunk.source} p.{chunk.page_number}] {chunk.text}"
        )
    return "\n\n".join(sections)


def generate_grounded_answer(
    query: str,
    chunks: list[RetrievedChunk],
    llm_provider: str,
    api_key: str,
    openai_model: str,
    ollama_base_url: str,
    ollama_model: str,
) -> str:
    if not chunks:
        return "I do not know based on the indexed documents."

    context = _format_context(chunks)
    user_prompt = (
        f"Question:\n{query}\n\n"
        f"Context:\n{context}\n\n"
        "Provide a concise answer grounded in context."
    )

    provider = (llm_provider or "auto").strip().lower()
    if provider == "auto":
        provider = "openai" if api_key else "ollama"

    if provider == "openai":
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY is missing. "
                "Set it or use LLM_PROVIDER=ollama for local mode."
            )
        client = OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model=openai_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
        )
        return response.choices[0].message.content or ""

    if provider == "ollama":
        payload = {
            "model": ollama_model,
            "stream": False,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "options": {"temperature": 0.1},
        }
        request = Request(
            url=f"{ollama_base_url.rstrip('/')}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=120) as response:
                body = json.loads(response.read().decode("utf-8"))
        except URLError as exc:
            raise ValueError(
                "Could not reach Ollama. Start Ollama and pull a model, "
                "or set OPENAI_API_KEY."
            ) from exc

        message = body.get("message", {})
        content = message.get("content", "")
        if content:
            return content
        raise ValueError("Ollama returned an empty response.")

    raise ValueError(
        f"Unsupported LLM_PROVIDER='{llm_provider}'. Use auto, openai, or ollama."
    )
