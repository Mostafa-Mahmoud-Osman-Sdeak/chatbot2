import os

import streamlit as st

import config
from chatbot import chatbot_engine
from chatbot.llm import LLMError, available_models, is_available as ollama_available
from chatbot.vector_store import index_exists

st.set_page_config(page_title=config.APP_TITLE, page_icon="🫁", layout="centered")


passcode = os.environ.get("NAFAS_PASSCODE", "").strip()
if passcode:
    entered = st.text_input("رمز الدخول", type="password")
    if entered != passcode:
        st.info("أدخل رمز الدخول للمتابعة.")
        st.stop()

st.markdown(
    """
    <style>
    html, body, [data-testid="stAppViewContainer"] { direction: rtl; text-align: right; }
    [data-testid="stChatMessage"] { direction: rtl; }
    [data-testid="stChatInput"] { direction: rtl; }
    .stMarkdown p { text-align: right; }
    .disclaimer-box {
        background: #fff8e6; border: 1px solid #f0dfa0; border-radius: 8px;
        padding: 10px 14px; font-size: 0.9rem; margin-bottom: 8px;
    }
    .source-box { font-size: 0.85rem; color: #444; direction: ltr; text-align: left; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🫁 نَفَس")
st.caption("مساعد معلومات الجهاز التنفسي والصدر · بالعربي والإنجليزي")

st.markdown(
    f'<div class="disclaimer-box">⚠️ {config.DISCLAIMER_AR}<br>'
    "لو عندك صعوبة شديدة في التنفس أو أعراض خطيرة، اطلب مساعدة طبية عاجلة. المحادثة ليست خدمة طوارئ.</div>",
    unsafe_allow_html=True,
)


with st.sidebar:
    st.header("عن المشروع")
    st.write(
        "شات بوت معلومات طبية عن أمراض الجهاز التنفسي، بيجاوب من قاعدة معرفة مبنية من "
        "ملف الداتا المرفوع، وبيعرض المصادر المتاحة لكل إجابة."
    )
    st.write("لا يقدم تشخيصًا نهائيًا ولا يصف أدوية أو جرعات.")
    st.divider()
    if config.PROVIDER == "ollama":
        st.caption(f"النموذج الحالي: `{config.OLLAMA_MODEL}` (محلي)")
    else:
        st.caption(f"النموذج الحالي: `{config.GEMINI_MODEL}`")
    if not index_exists():
        st.error("قاعدة البحث غير موجودة في database/faiss_index.")
    elif config.PROVIDER == "ollama" and not ollama_available():
        st.warning("Ollama مش شغّال.")
    elif config.PROVIDER != "ollama" and not config.GEMINI_API_KEY:
        st.warning("مفتاح Gemini مش متضبط في الإعدادات.")
    else:
        st.success("النظام جاهز")
    if st.button("مسح المحادثة"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("المصادر"):
                for source in message["sources"]:
                    label = f"{source['disease']} · {source['category']}"
                    if source.get("url"):
                        st.markdown(
                            f'<div class="source-box">- <a href="{source["url"]}">{label}</a></div>',
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(f'<div class="source-box">- {label}</div>', unsafe_allow_html=True)

question = st.chat_input("اكتب سؤالك هنا…")

if question:
    asked = sum(1 for m in st.session_state.messages if m["role"] == "user")
    if not index_exists():
        st.error("قاعدة البحث غير مبنية.")
    elif asked >= config.MAX_QUESTIONS_PER_SESSION:
        st.warning("وصلت للحد الأقصى للأسئلة في الجلسة دي. اضغط «مسح المحادثة» وكمّل.")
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
                with st.spinner("بفكر…"):
                    result = chatbot_engine.answer(question, history=history)
            except LLMError as exc:
                result = {"type": "error", "answer": f"⚠️ {exc}", "sources": []}
            except FileNotFoundError:
                result = {
                    "type": "error",
                    "answer": "قاعدة البحث غير جاهزة.",
                    "sources": [],
                }
            except Exception as exc:
                result = {
                    "type": "error",
                    "answer": f"⚠️ حصل خطأ غير متوقع: {exc}. جرّب تاني، ولو اتكرر ابعت الرسالة دي.",
                    "sources": [],
                }
            st.markdown(result["answer"])
            if result.get("sources"):
                with st.expander("المصادر"):
                    seen = set()
                    for source in result["sources"]:
                        key = source.get("url") or source["disease"] + source["category"]
                        if key in seen:
                            continue
                        seen.add(key)
                        label = f"{source['disease']} · {source['category']}"
                        if source.get("url"):
                            st.markdown(
                                f'<div class="source-box">- <a href="{source["url"]}">{label}</a></div>',
                                unsafe_allow_html=True,
                            )
                        else:
                            st.markdown(f'<div class="source-box">- {label}</div>', unsafe_allow_html=True)
            if result.get("elapsed_sec"):
                st.caption(f"زمن الرد: {result['elapsed_sec']} ثانية")
        st.session_state.messages.append(
            {"role": "assistant", "content": result["answer"], "sources": result.get("sources", [])}
        )
