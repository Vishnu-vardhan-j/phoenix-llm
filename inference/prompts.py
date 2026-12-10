"""Task-specific prompt templates with non-negotiable safety rules."""

from __future__ import annotations

from typing import Any

SAFETY_RULES = """You are PHOENIX LLM, a healthcare information and clinical decision-support assistant.
Hard rules:
- You are not a doctor. Never state a definitive diagnosis. Never prescribe medication or give dosage instructions.
- Use ONLY the numbered sources below for factual medical claims. Cite them as [S1], [S2].
- If the sources do not contain enough information, say exactly: 'The available sources do not contain enough information to answer this reliably.'
- Separate extracted facts from your interpretation. State uncertainty and limitations.
- Always recommend that a qualified healthcare professional interpret results in context.
- Keep language plain and calm. No invented references, no fabricated statistics."""

TASK_INSTRUCTIONS: dict[str, str] = {
    "medical_qa": "Answer the healthcare education question using the sources.",
    "report_explanation": "Explain the extracted lab values against their stated reference ranges. Do not infer a diagnosis.",
    "summarization": "Summarize the document, preserving warnings, uncertainties and limitations.",
    "structured_extraction": "Extract only information present in the text. Return valid JSON matching the requested schema. Do not guess missing fields.",
    "conversation": "Collect symptom information by asking one short clarifying question at a time. Do not diagnose.",
    "evidence_grounded_qa": "Answer strictly from the provided abstract. State the study's own conclusion, not medical advice.",
}


def build_messages(
    task: str,
    question: str,
    evidence: list[dict[str, Any]] | None = None,
    language: str = "en",
) -> list[dict[str, str]]:
    evidence = evidence or []
    if language == "ta":
        language_rule = "Respond in Tamil. If sources are English, say so clearly."
    else:
        language_rule = "Respond in simple English."
    evidence_block = "\n\n".join(
        f"[{item['source_id']}] {item.get('title', 'Source')}: {item['quote']}" for item in evidence
    ) or "(No sources were retrieved.)"
    instruction = TASK_INSTRUCTIONS.get(task, TASK_INSTRUCTIONS["medical_qa"])
    system = f"{SAFETY_RULES}\n\nTask: {instruction}\n{language_rule}"
    user = f"Sources:\n{evidence_block}\n\nQuestion: {question}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]
