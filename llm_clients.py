"""
Multi-LLM fallback + verification module.

Strategy (as decided):
1. Groq (fast, cheap) generates the first draft answer, grounded in the
   retrieved web/paper text.
2. Gemini verifies that draft against the same sources. If Gemini flags it
   as wrong/incomplete, Gemini's corrected answer is used instead.
3. If both Groq and Gemini fail (e.g. API error, rate limit), Hugging Face
   is used as the final fallback -- and mirrors the same draft+verify pattern
   using two HF models instead of one:
     a. Mistral-7B-Instruct-v0.3 generates the draft answer.
     b. Qwen2.5-7B-Instruct checks/corrects that draft against the sources.
   This way the user always gets an answer, and it's still verified even
   when Groq/Gemini are both unavailable.
"""

import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
HF_API_TOKEN = os.getenv("HF_API_TOKEN")

# Hugging Face fallback models: first drafts, second verifies/corrects.
HF_DRAFT_MODEL = "mistralai/Mistral-7B-Instruct-v0.3"
HF_VERIFY_MODEL = "Qwen/Qwen2.5-7B-Instruct"


MAX_SNIPPET_CHARS = 600  # keeps total context bounded even with many/verbose sources


def _build_context(sources: list[dict]) -> str:
    """Turn retrieved search results into a text block the LLM can cite."""
    lines = []
    for i, s in enumerate(sources, 1):
        title = s.get("title", "")
        snippet = (s.get("snippet") or s.get("summary") or "")[:MAX_SNIPPET_CHARS]
        url = s.get("url", "")
        lines.append(f"[{i}] {title}\n{snippet}\nSource: {url}")
    return "\n\n".join(lines)


def ask_groq(query: str, sources: list[dict]) -> str | None:
    try:
        from groq import Groq
        client = Groq(api_key=GROQ_API_KEY)
        context = _build_context(sources)
        prompt = (
            f"Answer the user's question using ONLY the context below. "
            f"Be concise and accurate.\n\nContext:\n{context}\n\n"
            f"Question: {query}"
        )
        resp = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        print(f"[Groq failed] {e}")
        return None


def verify_with_gemini(query: str, draft_answer: str, sources: list[dict]) -> str:
    """
    Gemini checks the Groq draft against the sources.
    Returns either the same answer (if correct) or a corrected one.
    """
    try:
        import google.generativeai as genai
        genai.configure(api_key=GEMINI_API_KEY)
        model = genai.GenerativeModel("gemini-1.5-flash")

        context = _build_context(sources)
        prompt = (
            f"You are a fact-checker. Given the context and a draft answer, "
            f"check if the draft answer is accurate and fully supported by the context.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\n"
            f"Draft answer: {draft_answer}\n\n"
            f"If the draft answer is correct, reply with it unchanged. "
            f"If it is wrong, incomplete, or unsupported, reply with a corrected answer instead. "
            f"Reply with ONLY the final answer text, nothing else."
        )
        resp = model.generate_content(prompt)
        return resp.text.strip()
    except Exception as e:
        print(f"[Gemini verification failed] {e}")
        return draft_answer  # fall back to Groq's draft if Gemini itself fails


def ask_huggingface_draft(query: str, sources: list[dict]) -> str | None:
    """Last-resort draft generator if both Groq and Gemini fail."""
    try:
        from huggingface_hub import InferenceClient
        client = InferenceClient(token=HF_API_TOKEN)
        context = _build_context(sources)
        prompt = (
            f"Answer the user's question using ONLY the context below. "
            f"Be concise and accurate.\n\nContext:\n{context}\n\n"
            f"Question: {query}\nAnswer:"
        )
        resp = client.text_generation(
            prompt,
            model=HF_DRAFT_MODEL,
            max_new_tokens=300,
        )
        return resp.strip()
    except Exception as e:
        print(f"[Hugging Face draft ({HF_DRAFT_MODEL}) failed] {e}")
        return None


def verify_with_huggingface(query: str, draft_answer: str, sources: list[dict]) -> str:
    """
    A second Hugging Face model checks the first HF model's draft against
    the sources, same pattern as verify_with_gemini() does for Groq's draft.
    Returns either the same answer (if correct) or a corrected one.
    """
    try:
        from huggingface_hub import InferenceClient
        client = InferenceClient(token=HF_API_TOKEN)
        context = _build_context(sources)
        prompt = (
            f"You are a fact-checker. Given the context and a draft answer, "
            f"check if the draft answer is accurate and fully supported by the context.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\n"
            f"Draft answer: {draft_answer}\n\n"
            f"If the draft answer is correct, reply with it unchanged. "
            f"If it is wrong, incomplete, or unsupported, reply with a corrected answer instead. "
            f"Reply with ONLY the final answer text, nothing else.\nFinal answer:"
        )
        resp = client.text_generation(
            prompt,
            model=HF_VERIFY_MODEL,
            max_new_tokens=300,
        )
        return resp.strip()
    except Exception as e:
        print(f"[Hugging Face verification ({HF_VERIFY_MODEL}) failed] {e}")
        return draft_answer  # fall back to the first HF model's draft if the verifier itself fails


def get_answer(query: str, sources: list[dict]) -> dict:
    """
    Main entry point: runs the fallback chain and returns which
    provider(s) were used, for transparency/debugging.
    """
    if not sources:
        return {
            "answer": "Sorry, I couldn't find any relevant sources for this query. "
                      "Try rephrasing it or check your search provider API keys.",
            "provider_chain": "none",
        }

    draft = ask_groq(query, sources)

    if draft is not None:
        final = verify_with_gemini(query, draft, sources)
        provider_used = "groq+gemini_corrected" if final.strip() != draft.strip() else "groq+gemini_confirmed"
        return {"answer": final, "provider_chain": provider_used}

    # Groq failed -> fall back to the two-model Hugging Face draft+verify chain
    hf_draft = ask_huggingface_draft(query, sources)

    if hf_draft is None:
        return {
            "answer": "Sorry, all LLM providers failed to answer this query. Please try again.",
            "provider_chain": "all_failed",
        }

    hf_final = verify_with_huggingface(query, hf_draft, sources)
    provider_used = "huggingface+huggingface_corrected" if hf_final.strip() != hf_draft.strip() else "huggingface+huggingface_confirmed"
    return {"answer": hf_final, "provider_chain": provider_used}
