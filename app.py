import os
import re

import streamlit as st

import config
from chatbot import chatbot_engine
from chatbot.llm import LLMError, available_models, is_available as ollama_available
from chatbot.vector_store import index_exists

st.set_page_config(page_title=config.APP_TITLE, page_icon="🫁", layout="centered", initial_sidebar_state="collapsed")

TEXT = {
    "ar": {
        "passcode": "رمز الدخول", "passcode_info": "أدخل رمز الدخول للمتابعة.",
        "subtitle": "RespiraAI · مساعد معلومات الجهاز التنفسي والصدر · بالعربي والإنجليزي",
        "disclaimer": config.DISCLAIMER_AR,
        "emergency": "لو عندك صعوبة شديدة في التنفس أو أعراض خطيرة، اطلب مساعدة طبية عاجلة. المحادثة ليست خدمة طوارئ.",
        "about": "عن المشروع",
        "about_text": "شات بوت معلومات طبية عن أمراض الجهاز التنفسي، بيجاوب من قاعدة معرفة مبنية من ملف الداتا المرفوع، وبيعرض المصادر المتاحة لكل إجابة.",
        "no_diagnosis": "لا يقدم تشخيصًا نهائيًا ولا يصف أدوية أو جرعات.",
        "model": "النموذج الحالي", "local": "محلي",
        "no_index": "قاعدة البحث غير موجودة في database/faiss_index.",
        "ollama_off": "Ollama مش شغّال.", "no_key": "مفتاح Gemini مش متضبط في الإعدادات.",
        "ready": "النظام جاهز", "clear": "مسح المحادثة", "sources": "المصادر",
        "try": "جرّب تسأل:", "placeholder": "اكتب سؤالك هنا…",
        "suggestions": ["ما هي أعراض الربو؟", "ما هي أعراض السل؟", "إمتى أروح الطوارئ؟"],
        "index_not_built": "قاعدة البحث غير مبنية.",
        "max_q": "وصلت للحد الأقصى للأسئلة في الجلسة دي. اضغط «مسح المحادثة» وكمّل.",
        "thinking": "بفكر…", "not_ready": "قاعدة البحث غير جاهزة.",
        "error": "حصل خطأ غير متوقع: {exc}. جرّب تاني، ولو اتكرر ابعت الرسالة دي.",
        "elapsed": "زمن الرد: {sec} ثانية",
    },
    "en": {
        "passcode": "Access code", "passcode_info": "Enter the access code to continue.",
        "subtitle": "RespiraAI · Respiratory and chest health information assistant · Arabic and English",
        "disclaimer": config.DISCLAIMER_EN,
        "emergency": "If you have severe difficulty breathing or serious symptoms, seek urgent medical help. This chat is not an emergency service.",
        "about": "About the project",
        "about_text": "A medical information chatbot about respiratory diseases. It answers from a knowledge base built from the uploaded data file and shows the available sources for every answer.",
        "no_diagnosis": "It does not provide a final diagnosis or prescribe medication or doses.",
        "model": "Current model", "local": "local",
        "no_index": "The search index is missing from database/faiss_index.",
        "ollama_off": "Ollama is not running.", "no_key": "The Gemini key is not configured.",
        "ready": "System ready", "clear": "Clear chat", "sources": "Sources",
        "try": "Try asking:", "placeholder": "Type your question here…",
        "suggestions": ["What are the symptoms of asthma?", "What are the symptoms of tuberculosis?", "When should I go to the emergency room?"],
        "index_not_built": "The search index is not built.",
        "max_q": "You reached the maximum number of questions for this session. Press “Clear chat” to continue.",
        "thinking": "Thinking…", "not_ready": "The search index is not ready.",
        "error": "An unexpected error occurred: {exc}. Please try again, and send this message if it repeats.",
        "elapsed": "Response time: {sec} seconds",
    },
}
lang_label = st.radio("اللغة / Language", ["العربية", "English"], horizontal=True, key="ui_language")
lang = "ar" if lang_label == "العربية" else "en"
T = TEXT[lang]
direction = "rtl" if lang == "ar" else "ltr"
align = "right" if lang == "ar" else "left"


passcode = os.environ.get("NAFAS_PASSCODE", "").strip()
if passcode:
    entered = st.text_input(T["passcode"], type="password")
    if entered != passcode:
        st.info(T["passcode_info"])
        st.stop()

st.markdown(
    """
    <style>
    html, body, [data-testid="stAppViewContainer"] { direction: __DIR__; text-align: __ALIGN__; }
    [data-testid="stChatMessage"] { direction: __DIR__; }
    [data-testid="stChatInput"] { direction: __DIR__; }
    .stMarkdown p { text-align: __ALIGN__; }
    .nafas-banner {
        background: linear-gradient(135deg, #0b2a4a 0%, #0e7c7b 100%);
        border-radius: 16px; padding: 22px 24px; margin-bottom: 14px;
        color: #ffffff; box-shadow: 0 6px 18px rgba(11, 42, 74, 0.18);
    }
    .nafas-banner h1 { margin: 0; font-size: 2rem; line-height: 1.2; font-weight: 800; }
    .nafas-banner p { margin: 6px 0 0 0; opacity: 1; font-size: 1rem; font-weight: 700; }
    .disclaimer-box {
        background: #fff3cd; border: 1px solid #e6c65c; border-radius: 12px;
        padding: 12px 16px; font-size: 0.95rem; margin-bottom: 10px; line-height: 1.7;
        color: #4a3400; font-weight: 700;
    }
    [data-testid="stChatMessage"], [data-testid="stChatMessage"] .stMarkdown,
    [data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li { color: #0a1f33 !important; font-weight: 600; }
    [data-testid="stAppViewContainer"] .stMarkdown p,
    [data-testid="stAppViewContainer"] .stMarkdown li { color: #0a1f33; font-weight: 600; }
    [data-testid="stExpander"] summary, [data-testid="stExpander"] summary p { color: #0a1f33 !important; font-weight: 700 !important; }
    [data-testid="stChatInput"] textarea { color: #0a1f33 !important; font-weight: 600; }
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] li { color: #0a1f33 !important; font-weight: 600; }
    .nafas-banner p, .nafas-banner h1 { color: #ffffff !important; }
    [data-testid="stChatMessage"] {
        border-radius: 14px; padding: 6px 10px; margin-bottom: 8px;
        box-shadow: 0 2px 8px rgba(11, 42, 74, 0.06);
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        background: #e3f2f1; border: 1px solid #bfe3e1;
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
        background: #ffffff; border: 1px solid #dce8ee;
    }
    .source-box { font-size: 0.92rem; color: #0a1f33; font-weight: 700; direction: ltr; text-align: left; background: #eef6f6; border: 1px solid #c8e2e0; border-radius: 10px; padding: 8px 10px; margin: 6px 0; line-height: 1.55; overflow-wrap: anywhere; word-break: break-word; }
    .source-box a { color: #054f4e; text-decoration: underline; font-weight: 700; overflow-wrap: anywhere; }
    .source-box a:hover { text-decoration: underline; }
    [data-testid="stSidebar"] { background: #eef4f7; }
    [data-testid="stSidebar"] h2 { color: #0b2a4a; }
    .stButton button {
        border-radius: 999px; border: 1px solid #0e7c7b; color: #0a1f33;
        background: #ffffff; padding: 6px 14px; font-weight: 700;
    }
    .stButton button p { color: #0a1f33 !important; font-weight: 700 !important; }
    .stButton button:hover p { color: #ffffff !important; }
    .stButton button:hover { background: #0e7c7b; color: #ffffff; }
    [data-testid="stChatInput"] textarea { border-radius: 12px; }
    [data-testid="stAppViewContainer"] .main .block-container { padding-top: 1.2rem; max-width: 820px; }
    .stMarkdown, .stMarkdown p, .stMarkdown li { overflow-wrap: break-word; word-break: break-word; }
    img, table { max-width: 100%; }
    @media (max-width: 640px) {
        [data-testid="stAppViewContainer"] .main .block-container { padding: 0.8rem 0.7rem 5.5rem 0.7rem; }
        .nafas-banner { padding: 16px 14px; border-radius: 14px; margin-bottom: 10px; }
        .nafas-banner h1 { font-size: 1.55rem; }
        .nafas-banner p { font-size: 0.92rem; line-height: 1.6; }
        .disclaimer-box { padding: 10px 12px; font-size: 0.86rem; line-height: 1.65; }
        [data-testid="stChatMessage"] { padding: 4px 6px; margin-bottom: 6px; }
        [data-testid="stHorizontalBlock"] { flex-direction: column; gap: 0.45rem; }
        [data-testid="stHorizontalBlock"] > div { width: 100% !important; flex: 1 1 auto !important; min-width: 0 !important; }
        .stButton button { width: 100%; min-height: 44px; white-space: normal; line-height: 1.5; }
        [data-testid="stChatInput"] { padding: 0 0.4rem; }
        [data-testid="stChatInput"] textarea { font-size: 16px; }
        [data-testid="stSidebar"] { display: none !important; }
        [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] { display: none !important; }
        html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] { background: #f7fbfa !important; color: #0a1f33 !important; font-weight: 600; }
        [data-testid="stAppViewContainer"] .stMarkdown p, [data-testid="stAppViewContainer"] .stMarkdown li,
        [data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li { color: #0a1f33 !important; font-weight: 600; }
        .disclaimer-box { color: #4a3400 !important; font-weight: 700; }
    }
    </style>
    """.replace("__DIR__", direction).replace("__ALIGN__", align),
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="nafas-banner"><h1>🫁 RespiraAI</h1>'
    f"<p>{T['subtitle']}</p></div>",
    unsafe_allow_html=True,
)

st.markdown(
    f'<div class="disclaimer-box">⚠️ {T["disclaimer"]}<br>{T["emergency"]}</div>',
    unsafe_allow_html=True,
)


with st.sidebar:
    st.header(T["about"])
    st.write(T["about_text"])
    st.write(T["no_diagnosis"])
    st.divider()
    if config.PROVIDER == "ollama":
        st.caption(f"{T['model']}: `{config.OLLAMA_MODEL}` ({T['local']})")
    else:
        st.caption(f"{T['model']}: `{config.GEMINI_MODEL}`")
    if not index_exists():
        st.error(T["no_index"])
    elif config.PROVIDER == "ollama" and not ollama_available():
        st.warning(T["ollama_off"])
    elif config.PROVIDER != "ollama" and not config.GEMINI_API_KEY:
        st.warning(T["no_key"])
    else:
        st.success(T["ready"])
    if st.button(T["clear"]):
        st.session_state.messages = []
        st.rerun()


def render_sources(sources):
    if not sources:
        return
    with st.expander(T["sources"]):
        for source in sources:
            label = f"{source['disease']} · {source['category']}"
            if source.get("url"):
                st.markdown(f'<div class="source-box">- <a href="{source["url"]}">{label}</a></div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="source-box">- {label}</div>', unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        content = message["content"]
        st.markdown(content)
        render_sources(message.get("sources"))

if not st.session_state.messages:
    st.write(T["try"])
    cols = st.columns(3)
    suggestions = T["suggestions"]
    for col, text in zip(cols, suggestions):
        if col.button(text, use_container_width=True):
            st.session_state.pending_question = text
            st.rerun()

question = st.chat_input(T["placeholder"]) or st.session_state.pop("pending_question", None)

if question:
    asked = sum(1 for m in st.session_state.messages if m["role"] == "user")
    if not index_exists():
        st.error(T["index_not_built"])
    elif asked >= config.MAX_QUESTIONS_PER_SESSION:
        st.warning(T["max_q"])
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            history = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.messages[:-1]
            ]
            try:
                with st.spinner(T["thinking"]):
                    result = chatbot_engine.answer(question, history=history, language=lang)
            except LLMError as exc:
                result = {"type": "error", "answer": f"⚠️ {exc}", "sources": []}
            except FileNotFoundError:
                result = {
                    "type": "error",
                    "answer": T["not_ready"],
                    "sources": [],
                }
            except Exception as exc:
                result = {
                    "type": "error",
                    "answer": "⚠️ " + T["error"].format(exc=exc),
                    "sources": [],
                }
            st.markdown(result["answer"])
            render_sources(result.get("sources"))
            if result.get("elapsed_sec"):
                st.caption(T["elapsed"].format(sec=result["elapsed_sec"]))
        st.session_state.messages.append(
            {"role": "assistant", "content": result["answer"], "sources": result.get("sources", [])}
        )
