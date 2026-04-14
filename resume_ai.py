import ollama
import requests
from bs4 import BeautifulSoup
from sentence_transformers import CrossEncoder
from resume_db import load_resume_chunks, load_resume_chunks_for_latest_upload

# ---------------- PROMPT ----------------
SYSTEM_PROMPT = """
You are a professional resume reviewer.

Return:
1. Score (0-100)
2. Match Analysis
3. Missing Skills
4. Suggestions
"""

# ---------------- JOB SCRAPER ----------------
def extract_job_description(url: str) -> str:
    r = requests.get(url, timeout=10)
    soup = BeautifulSoup(r.text, "html.parser")
    return soup.get_text()[:3000]

# ---------------- RERANK ----------------
def load_encoder():
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def rerank(query, docs):
    encoder = load_encoder()
    ranked = encoder.rank(query, docs, top_k=min(4, len(docs)))
    return "\n\n".join([docs[r["corpus_id"]] for r in ranked])

# ---------------- SEARCH ----------------
def search_context(prompt, session_id, job=None):
    docs = load_resume_chunks(session_id)

    if not docs:
        docs = load_resume_chunks_for_latest_upload()

    if not docs:
        return ""

    query = prompt + ("\n" + job if job else "")
    return rerank(query, docs)

# ---------------- LLM ----------------
def ask_llm(context, prompt, job=None):
    content = f"Resume:\n{context}\n\n"
    if job:
        content += f"Job:\n{job}\n\n"
    content += f"Task:\n{prompt}"

    res = ollama.chat(
        model="llama3.2:3b",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ],
    )

    return res["message"]["content"]

# ---------------- SCORE ----------------
def extract_score(text):
    import re
    m = re.search(r"(\d{1,3})", text)
    return int(m.group(1)) if m else None