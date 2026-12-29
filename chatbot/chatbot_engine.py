import math
import re
import time
from urllib.parse import urlparse

import config
from prompts.medical_prompt import SYSTEM_PROMPT, build_user_prompt
from .llm import get_client
from .retriever import search

FOLLOW_UP = re.compile(
    r"\b(it|its|that|those|them|this condition|and how|what about)\b|"
    r"أعراضه|اعراضه|علاجه|علاجها|أسبابه|اسبابه|وإيه|وايه|طب و|ومضاعفاته|والوقاية|منه|منها|ده|دي",
    re.I,
)

EMERGENCY_TERMS = [
    "مش قادر اتنفس", "مش قادره اتنفس", "صعوبة شديدة في التنفس", "صعوبه شديده في التنفس",
    "ألم في الصدر", "الم في الصدر", "شفايف زرقا", "شفايف زرقاء",
    "فقدان الوعي", "إغماء", "اغماء", "كحة دم", "كحه دم", "بكح دم",
    "can't breathe", "cannot breathe", "severe chest pain", "coughing blood",
    "choking", "انفاسي وقفت", "اختناق", "مش عارف اتنفس", "مش عارفة اتنفس",
    "صعوبة بالتنفس", "struggling to breathe", "severe shortness of breath",
]
EMERGENCY_PATTERN = re.compile("|".join(re.escape(t) for t in EMERGENCY_TERMS), re.IGNORECASE)

EMERGENCY_RESPONSE_AR = (
    "الأعراض دي ممكن تكون حالة طارئة. لا تعتمد على رد آلي: "
    "اتصل بالإسعاف على 123 فورًا أو اذهب لأقرب طوارئ الآن."
)
EMERGENCY_RESPONSE_EN = (
    "These symptoms may be an emergency. Do not rely on an automated reply: "
    "call emergency services now or go to the nearest emergency room."
)

MEDICATION_REQUEST = re.compile(
    r"جرع|كام حبا|كام حبة|كام حبه|كام قرص|حباية|حبة|حبه|أقراص|اقراص|برشام|أخد إيه|اخد ايه|اخد دواء|أوقف الدواء|اوقف الدواء|زود الجرع|"
    r"prescribe|what dose|how many pills|increase my dose|stop my medication", re.I)
DIAGNOSIS_REQUEST = re.compile(
    r"شخصني|شخّصني|عندي مرض ايه|عندي مرض إيه|diagnose me|tell me my diagnosis", re.I)

GUIDANCE_PATTERN = re.compile(
    r"أروح الطوارئ|اروح الطوارئ|روح الطوارئ|أروح المستشفى|اروح المستشفى|الطوارئ امتى|الطوارئ إمتى|"
    r"إمتى أروح|امتى اروح|امتى أروح|when should i go to the emergency|when to go to the emergency|"
    r"go to the emergency room|go to hospital|emergency room", re.I)

GUIDANCE_RESPONSE_AR = (
    "روح الطوارئ فورًا أو اتصل بالإسعاف على 123 لو عندك أي علامة من دول: "
    "صعوبة شديدة في التنفس أو صفير بيزيد، ألم أو ضغط في الصدر، شفايف أو وش أزرق، "
    "كحة بدم، دوخة شديدة أو إغماء، أو إنك مش قادر تتكلم جملة كاملة من ضيق النفس. "
    "دي علامات خطر ومينفعش تستنى عليها. لو الأعراض أخف من كده، الأفضل تكشف عند دكتور صدر في أقرب وقت."
)
GUIDANCE_RESPONSE_EN = (
    "Go to the emergency room now or call emergency services if you have any of these: "
    "severe difficulty breathing or worsening wheeze, chest pain or pressure, blue lips or face, "
    "coughing blood, severe dizziness or fainting, or being unable to speak a full sentence because of breathlessness. "
    "These are danger signs and should not wait. For milder symptoms, see a chest doctor as soon as you can."
)


def detect_guidance(text: str) -> bool:
    return bool(GUIDANCE_PATTERN.search(text))


def detect_emergency(text: str) -> bool:
    return bool(EMERGENCY_PATTERN.search(text))


def restricted_request(text: str) -> bool:
    return bool(MEDICATION_REQUEST.search(text) or DIAGNOSIS_REQUEST.search(text))


def is_arabic(text: str) -> bool:
    return any("؀" <= ch <= "ۿ" for ch in text)


def bounded_history(history=None) -> list:
    clean = []
    remaining = config.MAX_HISTORY_CHARS
    for message in reversed((history or [])[-config.MAX_HISTORY_MESSAGES:]):
        if not isinstance(message, dict) or message.get("role") not in {"user", "assistant"}:
            continue
        content = message.get("content")
        if not isinstance(content, str):
            continue
        content = content[:min(config.MAX_MESSAGE_CHARS, remaining)].strip()
        if content:
            clean.append({"role": message["role"], "content": content})
            remaining -= len(content)
        if remaining <= 0:
            break
    return list(reversed(clean))


def retrieval_query(question: str, history: list) -> str:
    prior = [m["content"] for m in history if m["role"] == "user"]
    if prior and len(question.split()) <= 24 and FOLLOW_UP.search(question):
        return "\n".join(prior[-2:] + [question])
    return question


def acceptable_hit(hit: dict) -> bool:
    if not math.isfinite(hit.get("score", float("nan"))):
        return False
    if not hit.get("text", "").strip():
        return False
    meta = hit.get("metadata", {})
    if meta.get("content_status") not in {"unverified_candidate", "verified"}:
        return False
    url = meta.get("source_url", "").strip()
    if url:
        parsed = urlparse(url)
        if parsed.scheme != "https" or not parsed.netloc:
            return False
    return True


def answer(question: str, client=None, top_k: int = config.TOP_K, history=None, language=None) -> dict:
    if not isinstance(question, str) or not question.strip() or len(question) > config.MAX_QUESTION_CHARS:
        raise ValueError("Question must be 1-2000 characters")
    started = time.time()
    question = question.strip()
    history = bounded_history(history)
    arabic = (language == "ar") if language in ("ar", "en") else is_arabic(question)
    if detect_emergency(question):
        return {"type": "emergency",
                "answer": EMERGENCY_RESPONSE_AR if arabic else EMERGENCY_RESPONSE_EN,
                "sources": [], "elapsed_sec": round(time.time() - started, 3)}
    if detect_guidance(question):
        return {"type": "guidance",
                "answer": GUIDANCE_RESPONSE_AR if arabic else GUIDANCE_RESPONSE_EN,
                "sources": [], "elapsed_sec": round(time.time() - started, 3)}
    if restricted_request(question):
        return {"type": "restricted",
                "answer": "لا أستطيع تشخيص حالتك أو وصف دواء أو تعديل جرعته. استشر طبيبك أو الصيدلي بخصوص العلاج." if arabic
                else "I cannot diagnose you, prescribe medicine or change a dose. Ask a clinician or pharmacist about treatment.",
                "sources": [], "elapsed_sec": round(time.time() - started, 3)}
    query = retrieval_query(question, history)
    hits = [h for h in search(query, top_k=top_k) if acceptable_hit(h)]
    hits = [h for h in hits if h.get("anchored") or h["score"] >= config.relevance_threshold()]
    if not hits:
        return {"type": "no_info",
                "answer": config.NO_INFO_AR if arabic else config.NO_INFO_EN,
                "sources": [], "elapsed_sec": round(time.time() - started, 3)}
    if config.REQUIRE_VERIFIED_SOURCES and any(h["metadata"].get("content_status") != "verified" for h in hits):
        return {"type": "review_required",
                "answer": "المحتوى المسترجع لم يُراجع بعد، والتوليد منه مقفول من الإعدادات." if arabic
                else "Retrieved content is not reviewed and generation from it is disabled in settings.",
                "sources": [], "elapsed_sec": round(time.time() - started, 3)}
    client = client or get_client()
    reply = client.generate(SYSTEM_PROMPT, build_user_prompt(question, hits, history, language="ar" if arabic else "en"))
    if not isinstance(reply, str) or not reply.strip():
        return {"type": "no_info",
                "answer": config.NO_INFO_AR if arabic else config.NO_INFO_EN,
                "sources": [], "elapsed_sec": round(time.time() - started, 3)}
    disclaimer = config.DISCLAIMER_AR if arabic else config.DISCLAIMER_EN
    sources = [
        {
            "disease": h["metadata"]["disease_name"],
            "category": h["metadata"]["category"],
            "url": h["metadata"]["source_url"],
            "content_status": h["metadata"]["content_status"],
            "score": round(h["score"], 3),
        }
        for h in hits
    ]
    return {
        "type": "answer",
        "answer": f"{reply}\n\n{disclaimer}",
        "sources": sources,
        "elapsed_sec": round(time.time() - started, 3),
    }
