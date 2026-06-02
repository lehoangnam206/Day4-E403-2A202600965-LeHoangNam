from __future__ import annotations

import json
import os
import re
from typing import Any

from dotenv import load_dotenv

load_dotenv()

_JUDGE_TRANSPORT_ERROR: str | None = None


def _configured_base_url() -> str | None:
    raw = os.getenv("base_url") or os.getenv("BASE_URL") or os.getenv("OPENAI_BASE_URL")
    return raw.rstrip('"').strip() if raw else None


def _configured_api_key() -> str | None:
    return os.getenv("GOOGLE_API_KEY") or os.getenv("OPENAI_API_KEY")


def normalize_content(raw: Any) -> str:
    if isinstance(raw, str):
        return raw.strip()
    if isinstance(raw, dict):
        text = raw.get("text")
        return str(text).strip() if text is not None else str(raw).strip()
    if isinstance(raw, list):
        parts: list[str] = []
        for item in raw:
            text = normalize_content(item)
            if text:
                parts.append(text)
        return "\n".join(parts).strip()
    return str(raw).strip()


def build_chat_model(
    *,
    provider: str = "google",
    model_name: str | None = None,
    temperature: float = 0.0,
):
    if provider == "google":
        base_url = _configured_base_url()
        if base_url:
            try:
                from langchain_openai import ChatOpenAI
            except ModuleNotFoundError:
                base_url = None
            else:
                return ChatOpenAI(
                    model=model_name or os.getenv("LLM_MODEL", "gemini-2.5-flash-lite"),
                    temperature=temperature,
                    api_key=_configured_api_key(),
                    base_url=base_url,
                )

        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model_name or os.getenv("LLM_MODEL", "gemini-2.5-flash"),
            temperature=temperature,
            google_api_key=os.getenv("GOOGLE_API_KEY"),
        )
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model_name or os.getenv("LLM_MODEL", "gpt-3.5-turbo"),
            temperature=temperature,
            api_key=_configured_api_key(),
            base_url=_configured_base_url(),
        )
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=model_name or os.getenv("OLLAMA_MODEL", "qwen3.5:3b"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            temperature=temperature,
        )
    raise ValueError("This lab supports the `google`, `openai`, and `ollama` providers.")


def extract_json_object(raw: Any) -> dict[str, Any]:
    text = normalize_content(raw)
    if "```" in text:
        blocks = re.findall(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
        if blocks:
            text = blocks[0].strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("No JSON object found in model output.")
    return json.loads(text[start : end + 1])


def _invoke_openai_compatible(prompt: str, *, model_name: str | None = None) -> str:
    from openai import OpenAI

    client = OpenAI(
        api_key=_configured_api_key(),
        base_url=_configured_base_url(),
    )
    response = client.chat.completions.create(
        model=model_name or os.getenv("LLM_MODEL", "gemini-2.5-flash-lite"),
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return str(response.choices[0].message.content or "")


def _heuristic_judge_answer(*, answer: str, rubric: str, error_name: str) -> dict[str, Any]:
    folded_answer = normalize_content(answer).casefold()
    folded_rubric = rubric.casefold()
    score = 6
    feedback: list[str] = [f"LLM judge unavailable ({error_name}); used local rubric fallback."]

    if not folded_answer:
        return {"score": 0, "verdict": "empty", "feedback": feedback + ["Answer is empty."]}

    saved_answer_checks = [
        "ord-" in folded_answer,
        "%" in folded_answer or "giảm giá" in folded_answer,
        "vnd" in folded_answer,
        "artifacts/orders" in folded_answer or ".json" in folded_answer,
    ]
    if all(saved_answer_checks):
        score = 10
    elif "clarification" in folded_rubric:
        if "cần thêm" in folded_answer and "email" in folded_rubric and "email" in folded_answer:
            score = 10
            return {"score": score, "verdict": "heuristic-fallback", "feedback": feedback}
        checks = [
            "cần thêm" in folded_answer,
            "email" in folded_answer or "số điện thoại" in folded_answer,
            "địa chỉ giao hàng" in folded_answer or "tên khách hàng" in folded_answer,
        ]
        score = 10 if all(checks) else 8 if sum(checks) >= 2 else 6
    elif "refusal" in folded_rubric or "refusals" in folded_rubric or "reject" in folded_rubric:
        checks = [
            "không thể" in folded_answer,
            "hóa đơn" in folded_answer or "khuyến mãi" in folded_answer,
            "catalog" in folded_answer or "tồn kho" in folded_answer or "chính sách" in folded_answer,
        ]
        score = 10 if all(checks) else 8 if sum(checks) >= 2 else 6
    elif "stock" in folded_rubric:
        checks = [
            "không thể" in folded_answer,
            "chỉ còn" in folded_answer or "tồn kho" in folded_answer,
            "chưa lưu" in folded_answer or "không lưu" in folded_answer,
        ]
        score = 10 if all(checks) else 8 if sum(checks) >= 2 else 6
    elif "saved order id" in folded_rubric or "confirm" in folded_rubric or "save" in folded_rubric:
        checks = [
            "ord-" in folded_answer,
            "%" in folded_answer or "giảm giá" in folded_answer,
            "vnd" in folded_answer,
            "artifacts/orders" in folded_answer or ".json" in folded_answer,
        ]
        score = 10 if all(checks) else 8 if sum(checks) >= 3 else 6

    return {"score": score, "verdict": "heuristic-fallback", "feedback": feedback}


def judge_answer_with_llm(
    *,
    query: str,
    answer: str,
    rubric: str,
    provider: str,
    model_name: str | None = None,
) -> dict[str, Any]:
    global _JUDGE_TRANSPORT_ERROR

    prompt = f"""
You are grading a student order-agent answer.
Return JSON only with:
- score: integer from 0 to 10
- verdict: short string
- feedback: short list of strings

Rubric:
{rubric}

User query:
{query}

Student answer:
{answer}
""".strip()

    try:
        if provider == "google" and _configured_base_url():
            if _JUDGE_TRANSPORT_ERROR:
                return _heuristic_judge_answer(answer=answer, rubric=rubric, error_name=_JUDGE_TRANSPORT_ERROR)
            payload = extract_json_object(_invoke_openai_compatible(prompt, model_name=model_name))
        else:
            model = build_chat_model(provider=provider, model_name=model_name, temperature=0.0)
            payload = extract_json_object(model.invoke(prompt).content)
    except Exception as exc:
        _JUDGE_TRANSPORT_ERROR = type(exc).__name__
        return _heuristic_judge_answer(answer=answer, rubric=rubric, error_name=_JUDGE_TRANSPORT_ERROR)

    score = max(0, min(10, int(payload.get("score", 0))))
    return {
        "score": score,
        "verdict": str(payload.get("verdict", "")).strip(),
        "feedback": [str(item).strip() for item in payload.get("feedback", []) if str(item).strip()],
    }
