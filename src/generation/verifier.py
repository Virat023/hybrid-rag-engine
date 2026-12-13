import re

from pydantic import BaseModel


class VerificationReport(BaseModel):
    is_grounded: bool
    cited_chunk_ids: list[str]
    invalid_citations: list[str]
    support_ratio: float


STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "what", "when", "where", "which", "who",
    "how", "why", "can", "will", "into", "their", "there", "these", "those", "also",
    "based", "highest", "ranked", "retrieved", "passages",
}


class GroundingVerifier:
    def verify(self, answer: str, retrieved_chunks: list[dict]) -> VerificationReport:
        if "insufficient evidence in indexed documents" in answer.lower():
            return VerificationReport(
                is_grounded=True,
                cited_chunk_ids=[],
                invalid_citations=[],
                support_ratio=1.0,
            )

        valid_ids = {c["chunk_id"] for c in retrieved_chunks}
        raw_citations = re.findall(r"\[([A-Za-z0-9_.\-]+)\]", answer)
        cited_valid = [cid for cid in raw_citations if cid in valid_ids]
        invalid = [cid for cid in raw_citations if cid not in valid_ids]

        # Compute lexical grounding ratio against cited (or retrieved) context
        target_chunks = [c for c in retrieved_chunks if c["chunk_id"] in cited_valid] or retrieved_chunks
        context_tokens = set(re.findall(r"[a-z0-9]{3,}", " ".join(c["text"] for c in target_chunks).lower())) - STOPWORDS

        clean_answer = re.sub(r"\[[A-Za-z0-9_.\-]+\]", "", answer)
        answer_tokens = set(re.findall(r"[a-z0-9]{3,}", clean_answer.lower())) - STOPWORDS

        if not answer_tokens:
            support_ratio = 1.0
        else:
            supported = len(answer_tokens & context_tokens)
            support_ratio = round(supported / len(answer_tokens), 4)

        is_grounded = (len(invalid) == 0) and (len(cited_valid) > 0) and (support_ratio >= 0.45)

        return VerificationReport(
            is_grounded=is_grounded,
            cited_chunk_ids=list(dict.fromkeys(cited_valid)),
            invalid_citations=list(dict.fromkeys(invalid)),
            support_ratio=support_ratio,
        )
