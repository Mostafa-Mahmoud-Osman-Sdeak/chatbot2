import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_ORIGINAL_DIR = BASE_DIR / "data" / "original"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
INDEX_DIR = BASE_DIR / "database" / "faiss_index"
OUTPUTS_DIR = BASE_DIR / "outputs"

DATASET_FILENAME = "DiagnoTech_Respiratory_All_Categories.csv"

PROVIDER = os.environ.get("NAFAS_PROVIDER", "gemini")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = os.environ.get("NAFAS_GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_FALLBACK_MODEL = os.environ.get("NAFAS_GEMINI_FALLBACK", "gemini-3.5-flash")
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
OLLAMA_MODEL = os.environ.get("NAFAS_MODEL", "qwen2.5:3b")
OLLAMA_BASE_URL = os.environ.get("NAFAS_OLLAMA_URL", "http://localhost:11434")
REQUEST_TIMEOUT = int(os.environ.get("NAFAS_TIMEOUT", "60"))
MAX_QUESTIONS_PER_SESSION = int(os.environ.get("NAFAS_MAX_QUESTIONS", "25"))

EMBEDDING_MODEL = "BAAI/bge-m3"
ONNX_MODEL_REPO = "Teradata/bge-m3"
E5_ONNX_REPO = "intfloat/multilingual-e5-small"
E5_ONNX_FILE = "onnx/model_qint8_avx512_vnni.onnx"
EMBEDDING_BACKEND = "onnx-e5"
DEVICE = "cpu"
BATCH_SIZE = 8

CHUNK_SIZE = 800
CHUNK_OVERLAP = 120

TOP_K = 5
RELEVANCE_THRESHOLD = 0.42


def relevance_threshold() -> float:
    backend = os.environ.get("BGE_BACKEND", EMBEDDING_BACKEND)
    return 0.82 if backend == "onnx-e5" else RELEVANCE_THRESHOLD

MAX_QUESTION_CHARS = 2000
MAX_HISTORY_MESSAGES = 6
MAX_MESSAGE_CHARS = 1200
MAX_HISTORY_CHARS = 4800

REQUIRE_VERIFIED_SOURCES = False

DISCLAIMER_AR = "هذه معلومات توعوية عامة وليست تشخيصًا طبيًا. استشر طبيبًا للحالة الفعلية."
DISCLAIMER_EN = "This is general health information, not a medical diagnosis. Consult a doctor for your actual condition."

NO_INFO_AR = "المعلومات المتاحة عندي لا تغطي سؤالك بشكل كافٍ، ولا أريد أن أخترع إجابة. الأفضل استشارة طبيب."
NO_INFO_EN = "The information I have does not adequately cover your question, and I will not invent an answer. Please consult a doctor."

APP_TITLE = "نَفَس · RespiraAI · مساعد معلومات الجهاز التنفسي"
