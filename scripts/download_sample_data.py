import json
from pathlib import Path

import httpx
from huggingface_hub import HfApi, hf_hub_download

RAW_DIR = Path("data/raw")
EVAL_PATH = Path("data/eval_dataset.json")
REPO_ID = "vectara/open_ragbench"


def main(num_papers: int = 5) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    repo_files = api.list_repo_files(repo_id=REPO_ID, repo_type="dataset")

    def find_and_load(target_name: str) -> dict:
        matches = [f for f in repo_files if f.endswith(f"/{target_name}") or f == target_name]
        chosen = next((m for m in matches if "arxiv" in m), matches[0])
        local_path = hf_hub_download(repo_id=REPO_ID, filename=chosen, repo_type="dataset")
        return json.loads(Path(local_path).read_text(encoding="utf-8"))

    pdf_urls = find_and_load("pdf_urls.json")
    queries = find_and_load("queries.json")
    qrels = find_and_load("qrels.json")
    answers = find_and_load("answers.json")

    downloaded = {p.stem for p in RAW_DIR.glob("*.pdf")}
    if len(downloaded) < num_papers:
        target_docs = list({rel["doc_id"] for rel in qrels.values()})[:num_papers]
        with httpx.Client(timeout=30.0, follow_redirects=True, headers={"User-Agent": "hybrid-rag-engine/0.1"}) as client:
            for doc_id in target_docs:
                if doc_id in downloaded:
                    continue
                url = pdf_urls.get(doc_id)
                if not url:
                    continue
                resp = client.get(url)
                if resp.status_code == 200 and resp.content.startswith(b"%PDF"):
                    (RAW_DIR / f"{doc_id}.pdf").write_bytes(resp.content)
                    downloaded.add(doc_id)

    # Load ground-truth section titles/snippets from corpus/{doc_id}.json
    corpus_docs: dict[str, dict] = {}
    for doc_id in downloaded:
        corpus_file = f"pdf/arxiv/corpus/{doc_id}.json"
        if corpus_file in repo_files:
            local_c = hf_hub_download(repo_id=REPO_ID, filename=corpus_file, repo_type="dataset")
            corpus_docs[doc_id] = json.loads(Path(local_c).read_text(encoding="utf-8"))

    eval_samples = []
    for q_id, rel in qrels.items():
        doc_id = rel["doc_id"]
        if doc_id in downloaded and q_id in queries and q_id in answers:
            sec_idx = rel.get("section_id", 0)
            sec_text = ""
            if doc_id in corpus_docs:
                sections = corpus_docs[doc_id].get("sections", [])
                if 0 <= sec_idx < len(sections):
                    sec_text = sections[sec_idx].get("text", "")[:400]
            eval_samples.append(
                {
                    "query_id": q_id,
                    "doc_id": doc_id,
                    "section_id": sec_idx,
                    "gold_section_snippet": sec_text,
                    "query": queries[q_id]["query"],
                    "type": queries[q_id].get("type", "unknown"),
                    "source": queries[q_id].get("source", "text"),
                    "ground_truth_answer": answers[q_id],
                }
            )

    EVAL_PATH.write_text(json.dumps(eval_samples, indent=2), encoding="utf-8")
    print(f"Updated {EVAL_PATH} with {len(eval_samples)} section-annotated QA pairs.")


if __name__ == "__main__":
    main()
