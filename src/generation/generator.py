import os

from openai import OpenAI
from pydantic import BaseModel


class GenerationResult(BaseModel):
    answer: str
    model_used: str
    used_fallback: bool


SYSTEM_PROMPT = """You are a precise technical and research assistant.
Answer the user's question using ONLY the provided context chunks.
Rules:
1. Cite the exact chunk ID in square brackets like [2405.07102v3_p4_c12] immediately after every factual claim.
2. If the provided context does not contain enough information to answer the question, respond strictly with: "Insufficient evidence in indexed documents."
3. Do not extrapolate beyond the text or tables provided."""


class GroundedGenerator:
    def __init__(self) -> None:
        self.api_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.base_url = os.getenv("OPENAI_BASE_URL") or None
        self.model = os.getenv("LLM_MODEL", "gpt-4o-mini")
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url) if self.api_key else None

    def generate(self, query: str, chunks: list[dict]) -> GenerationResult:
        if not chunks:
            return GenerationResult(
                answer="Insufficient evidence in indexed documents.",
                model_used="none",
                used_fallback=True,
            )

        context_blocks = [
            f"--- CHUNK [{c['chunk_id']}] (Doc: {c['doc_id']}, Page: {c['page_no']}, Section: {c['section_title']}) ---\n{c['text']}"
            for c in chunks
        ]
        context_str = "\n\n".join(context_blocks)

        if self.client is not None:
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=0.0,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"Context:\n{context_str}\n\nQuestion: {query}",
                    },
                ],
            )
            answer = (response.choices[0].message.content or "").strip()
            return GenerationResult(answer=answer, model_used=self.model, used_fallback=False)

        # Deterministic extractive synthesis when no external LLM API key is configured
        top_chunks = chunks[:2]
        snippets = []
        for c in top_chunks:
            body = c["text"].split("\n", 1)[-1].strip()
            snippets.append(f"{body[:350]} [{c['chunk_id']}]")
        synthesized = "Based on the highest-ranked retrieved passages:\n\n" + "\n\n".join(snippets)
        return GenerationResult(
            answer=synthesized,
            model_used="extractive-fallback",
            used_fallback=True,
        )
