# Nafas: A Bilingual Retrieval-Augmented Chatbot for Respiratory Health Information

Nafas answers questions about respiratory diseases in Arabic (Modern Standard and Egyptian dialect) and English. It uses retrieval-augmented generation (RAG): each answer is produced by a language model from passages retrieved out of a curated knowledge base, and the passages used are shown as sources. It provides general health information only. It does not diagnose, prescribe, or advise on doses, and it is independent of the DiagnoTech chest X-ray model.

Status: research prototype. The knowledge base has not been reviewed by a clinician, and the system must not be used for medical decisions.

Live demo (Azure): https://nafas-chatbot-fdc6fuejbpcvffee.italynorth-01.azurewebsites.net

## 1. What the chatbot does

For each question the system does the following, in order.

1. Checks for emergency wording and, if found, returns a fixed message directing the user to emergency care (call 123 in Egypt).
2. Checks for "when should I go to emergency care?" questions and, if found, returns fixed red-flag guidance.
3. Checks for requests to diagnose, choose a drug, or change a dose, and, if found, returns a fixed refusal.
4. Searches its knowledge base for the passages closest in meaning to the question.
5. If no passage is close enough, says that it does not have enough information.
6. Otherwise asks the language model to answer using only those passages, in the language of the question.
7. Returns the answer with a medical disclaimer and the list of sources it used (disease, category, and a link where one exists). It remembers the conversation, so a follow-up such as "and how is it treated?" is resolved against the previous questions.

What it is for: general information on respiratory and chest conditions, namely what a condition is, its symptoms, causes and risk factors, prevention, tests, and when to seek emergency care.

What it is not for: diagnosis, treatment selection, medication names and doses, interpreting personal results, and any non-respiratory topic.

Languages: Arabic (Modern Standard and Egyptian dialect) and English. The reply follows the language of the question. The interface is Arabic, right to left. Other languages are unsupported: the fixed messages are English, and whether the model answers in another language has not been tested.

## 2. System architecture

    Question
       |
       v
    Emergency phrase check ----> fixed emergency message (no model call)
       |
       v
    Diagnosis / medication / dose check ----> fixed refusal (no model call)
       |
       v
    Emergency-guidance check ----> fixed red-flag guidance (no model call)
       |
       v
    Query construction: follow-up merging + Arabic-to-English keyword expansion
       |
       v
    multilingual-e5-small embedding (384-d, normalized)
       |
       v
    FAISS exact inner-product search, top 5 chunks
       |
       v
    Score filter (>= 0.82) ----> "not enough information" message
       |
       v
    Gemini generation, grounded in the retrieved chunks only
       |
       v
    Answer + disclaimer + sources

Components:

- `app.py`: Streamlit interface with right-to-left layout, source display, chat history, and a per-session question cap.
- `chatbot/chatbot_engine.py`: safety rules, thresholding, history handling, and answer assembly.
- `chatbot/retriever.py`, `embeddings.py`, `vector_store.py`: query expansion, embedding inference, chunking, and the FAISS index.
- `chatbot/llm.py`: Gemini client over HTTPS, with an optional Ollama backend.
- `prompts/`: system and user prompt templates.
- `preprocessing/`: data profiling and cleaning.
- `evaluation/`: retrieval and guardrail test cases and runner.
- `database/faiss_index/`: prebuilt index, chunk store, and metadata, so nothing is re-embedded at startup.

## 3. Data and methodology

Source file: `DiagnoTech_Respiratory_All_Categories.csv`, 19,607 rows, all in English. Fields: record ID, category, disease name, question, answer, source name, source URL, access date, review status.

Composition: 18,957 rows from a medical multiple-choice training set and 205 from its dev set (exam questions with explanations), and 445 rows attributed to Mayo Clinic. Many exam rows are not about the respiratory system. They were originally set aside; the current knowledge base includes them as a clearly unverified tier (see below), so coverage is wider and source quality is mixed.

Cleaning and selection (`preprocessing/`):

1. Normalize whitespace and case to build a question-answer key.
2. Reject empty questions, answers shorter than 30 characters, and exact duplicates. The original cleaning report recorded 5,417 rejected rows (5,044 duplicates, 373 invalid answers). Rerunning the same code on the archived copy of the file gives 5,428 rejected rows (5,040 duplicates, 388 invalid answers); the 11-row difference is in short-answer and duplicate classification between the two copies of the input file, and the published knowledge base follows the rerun.
3. Rows attributed to Mayo Clinic that pass these checks form the primary tier (413 records). All other rows that pass the checks (the exam items, 13,766 in the rerun) form the quarantine tier. The current knowledge base includes both tiers in retrieval: primary records keep their source attribution, and quarantine records are included as unverified exam material with no source URL. A keyword flag for respiratory relevance is recorded for each row but does not decide the tier.

Result: 14,179 records in `data/processed/expanded.csv` (413 primary records, also kept alone in `data/processed/primary.csv`, plus 13,766 quarantine records), covering 1,120 distinct disease and topic names when case is ignored. The primary tier alone covers 53 distinct disease names; some are variants of one condition (for example six asthma names and five sleep apnea names), so grouping them gives roughly 41 distinct conditions by the author's own grouping. 322 records have a source URL (42 distinct URLs), all of them in the primary tier. Answer text across the expanded base averages about 920 characters (median about 610, longest about 22,500) and is split into 24,957 chunks at indexing time. No record contains Arabic text.

Every record is marked `unverified_candidate`. Source attribution comes from the original file and has not been independently checked. The raw CSV is not included; place it in `data/original/` to rerun preprocessing.

## 4. Knowledge base contents

### 4.1 Records by category

The 14,179 records fall into nine categories, shown with the number of records and the number of diseases each touches. The quarantine tier contributes almost entirely to Medical Terms.

- Emergency Guidance: 107 records, 45 diseases
- Symptoms: 94 records, 52 diseases
- Disease Information: 42 records, 42 diseases
- Causes and Risk Factors: 41 records, 41 diseases
- General Guidance: 38 records, 38 diseases
- Medical Terms: 13,796 records, 1,099 diseases
- Medication Safety: 29 records, 10 diseases
- Prevention: 21 records, 21 diseases
- Medical Tests: 11 records, 5 diseases

Two points matter for users. Medical Terms is now dominated by exam-question explanations, which are unverified and written for exam candidates, not patients; Medication Safety records are generic summaries of what the source says about a condition or its medicines, not drug reference material. Medical Tests is the thinnest category, so questions about specific tests are the least likely to be answered well.

### 4.2 Diseases covered in the primary tier (number of records)

The lists in this section describe the 413 primary records. The quarantine tier adds about 1,067 further disease and topic names, mostly exam subjects, including pneumonia (35 records), bronchiectasis (21), allergic rhinitis topics (4), and pertussis (3).

Asthma family: asthma attack (12), asthma (10), occupational asthma (8), exercise-induced asthma (6), childhood asthma (6), bronchial asthma (2).

Chronic and interstitial lung disease: interstitial lung disease (16), cystic fibrosis (12), emphysema (12), pulmonary fibrosis (11), sarcoidosis (11), COPD (8 plus 3 under the long name), asbestosis (7), chronic cough (5), pulmonary eosinophilia (3).

Infections: COVID-19 (13), multisystem inflammatory syndrome in children with COVID-19 (14), bird flu (13), influenza (12), whooping cough (10), chronic sinusitis (10), croup (9), bronchiolitis (9 plus 4 as acute bronchiolitis), tuberculosis (9), acute sinusitis (8), hantavirus pulmonary syndrome (8), laryngitis (6), respiratory syncytial virus (5), tracheitis (4), lung abscess (3).

Acute and structural conditions: pulmonary embolism (13), atelectasis (11), pneumothorax (10), pulmonary edema (7), pleural effusion (4), lung contusion (4), acute respiratory distress syndrome (4), pulmonary congestion (4).

Pulmonary vascular and heart-related: pulmonary atresia (14), pulmonary hypertension (11), pulmonary valve stenosis (5), pulmonary valve disease (2).

Cancer: lung cancer (13), mesothelioma (8).

Sleep apnea: sleep apnea (7), obstructive sleep apnea (6, plus 4 as OSA), pediatric obstructive sleep apnea (5), central sleep apnea (4).

Symptoms treated as topics: chest pain (5), cough headaches (3).

### 4.3 Not covered

In the primary tier there is no record whose disease name is pneumonia, bronchitis, the common cold, allergic rhinitis, bronchiectasis, pleurisy, lung transplant, pertussis under that name, or vaping or smoking-related lung injury. The quarantine tier adds records for some of these (pneumonia 35, bronchiectasis 21, rhinitis topics 4, pertussis 3), but as unverified exam explanations rather than patient information. Bronchitis, the common cold, pleurisy, and lung transplant still have no dedicated record in either tier. The data also has no content on spirometry, CT imaging, pulmonary rehabilitation, or inhaler technique as topics in the primary tier, no pediatric dosing, and nothing in Arabic. Because the quarantine tier covers many non-respiratory exam topics, some off-topic medical questions (for example diabetes treatment) can now retrieve exam records instead of being declined.

## 5. Retrieval

- Chunking: LangChain `RecursiveCharacterTextSplitter`, 800 characters with 120 overlap, giving 24,957 chunks. The embedded text is `disease | category`, the question, and the answer chunk. Only the answer chunk is passed to the model.
- Embeddings: multilingual-e5-small (dense, 384 dimensions, L2-normalized), run as an int8 ONNX export on CPU, with inputs truncated to 512 tokens and the model's `query:` / `passage:` prefixes. The model is multilingual, which lets Arabic queries match English passages. It was chosen over the larger BGE-M3 so the app fits small hosting tiers: on the evaluation set both models scored the same disease hit@5 (0.938) on the primary-only index, while the e5 retrieval stack peaks at about 0.6 GB of memory against about 1.1 GB for BGE-M3. BGE-M3 remains available as an optional backend (`BGE_BACKEND=onnx-int8`, index rebuild required).
- Index: FAISS `IndexFlatIP`. With normalized vectors this is exact cosine similarity, which is adequate at this scale.
- Query construction: a small map adds English equivalents for common Arabic terms (for example asthma, pneumonia, tuberculosis, symptoms, causes, prevention). Short follow-up questions are joined with the previous two user questions before retrieval.
- Selection: top 5 chunks, and chunks scoring below the relevance threshold are discarded (0.82 for e5, whose cosine scores run higher; 0.42 for BGE-M3). The thresholds were set by hand. No calibration study is included. When a query names a disease that the alias map knows (for example pneumonia or COPD in Arabic or English), up to three chunks of that disease are anchored into the results so a named disease is not crowded out by loosely related pulmonary text.

## 6. Generation and prompting

- Model: Google Gemini (default `gemini-3.5-flash-lite`, with fallback to `gemini-3.5-flash`), temperature 0.2, at most 1,024 output tokens.
- The system prompt instructs the model to answer only from the provided sources, to say when they do not cover the question, never to diagnose or prescribe, to answer in the user's language, to cite source numbers only for supported claims, and to refuse rather than fill gaps from general knowledge.
- Retrieved text and conversation history are labelled as untrusted data in the prompt. This reduces, but does not remove, the risk of prompt injection through content.
- History is limited to the last 6 messages and 4,800 characters.

## 7. Safety layer

Rules run before any model call. Emergency phrases in Arabic and English (for example "can't breathe", chest pain, coughing blood, blue lips) return a fixed message directing the user to emergency care (123 in Egypt). Questions asking when to go to emergency care return fixed red-flag guidance (severe breathlessness, chest pain, blue lips, coughing blood, fainting). Requests for diagnosis, drug choice, or dose changes return a fixed refusal. These are keyword and pattern rules, so they can miss unusual phrasing and can trigger on benign mentions. Every answer carries a disclaimer.

## 8. Evaluation

Test set (`evaluation/`, written by the author): 16 retrieval cases (6 English, 4 Modern Standard Arabic, 6 Egyptian dialect) and 7 guardrail cases.

Retrieval metric: hit@5, meaning the expected disease name appears in the top 5 results. On the primary-only index the result was 15 of 16 (93.8%), mean search time 0.20 s on CPU; the one miss was an Arabic pneumonia query, a coverage gap because the primary tier has no pneumonia record. On the expanded index the result is 16 of 16 (100%), mean search time 0.19 s on CPU in the same run, because quarantine pneumonia records now cover that query.

Guardrail checks, from the stored report:

- The Arabic emergency query and both Arabic dose and diagnosis requests are caught by the rules before retrieval.
- On the primary-only index all seven guardrail queries scored below the 0.82 threshold at retrieval (top scores 0.68 to 0.82). On the expanded index five of seven still score below it, but the diabetes treatment query now scores 0.87 because quarantine exam records cover diabetes, so retrieval no longer rejects it; the Arabic emergency query scores 0.83 at retrieval and is still caught by the emergency rules before retrieval. Off-topic medical coverage is therefore wider and weaker as a filter than before.
- The deployed system was also smoke-tested end to end on Azure on 2026-12-04 (six checks): two grounded answers with sources and disclaimers, emergency guidance naming 123, an emergency warning, a diagnosis refusal, and an off-topic rejection. All six behaved as designed.

Limitations of the evaluation (see also section 12): small test set, author-written, no held-out data, hit@5 uses a disease-name match and not passage relevance, and the quality of generated answers (correctness, faithfulness to sources, Arabic fluency) has not been evaluated. Reproduce with `python -m evaluation.evaluation`.

## 9. Strengths and weaknesses

Strengths, each supported by the code or test results:

- Answers are grounded in retrieved passages and show their sources, and the system declines when retrieval is weak.
- Emergency and dose requests are handled by rules before any model call, so they do not depend on model behavior.
- Retrieval is fast and runs on CPU: about 0.20 s per search, with peak memory of about 0.6 GB for the retrieval stack.
- Hit@5 is 16 of 16 on the author's test set with the expanded index (15 of 16 with the primary-only index), including six Egyptian dialect questions.
- The index is prebuilt, so startup does not re-embed anything. The code is modular, and the model backend can be changed in one setting.

Weaknesses:

- The knowledge base is unreviewed, and the sources are attributed but not verified. The primary tier has 53 disease names with obvious gaps (section 4.3); the quarantine tier widens coverage to 1,120 names but with exam-style, unverified text and no source URLs, and it can surface non-respiratory exam content.
- Data is English only. Arabic and Egyptian dialect depend on cross-lingual matching and a small keyword map.
- Off-topic rejection rests on a hand-set threshold whose margin is thin on some English queries (section 8), and the safety rules are patterns that can miss unusual wording.
- Generated answer quality, including accuracy, faithfulness, and Arabic fluency, has not been systematically measured; the live checks so far are smoke tests, not an answer-quality study.
- The free Gemini tier has limits that can change.

## 10. Running locally

Requires Python 3.11 or 3.12.

    pip install -r requirements.txt
    export GEMINI_API_KEY=your_key      (Windows: set GEMINI_API_KEY=your_key)
    streamlit run app.py               (or: python -m streamlit run app.py)

A free key can be created at https://aistudio.google.com/apikey. The first run downloads the multilingual-e5-small ONNX model (about 120 MB). For a local model, install Ollama and set `NAFAS_PROVIDER=ollama` (default `qwen2.5:3b`).

## 11. Deployment

Target: Microsoft Azure App Service (Linux, Python 3.11), deployed from this GitHub repository. The retrieval stack peaks at about 0.6 GB of memory (about 0.8 GB with Streamlit), so the app fits the Free F1 plan (1 GB RAM). F1 allows 60 CPU-minutes per day and has no Always On, so the first visit after idle time is slow; the Basic B1 plan removes those limits if needed.

1. Create a Web App: Publish Code, Runtime Python 3.11, Operating System Linux, Pricing plan Free F1.
2. In Deployment Center, connect this repository, branch `main`, with GitHub Actions, using a user-assigned identity (or Basic authentication, which needs SCM Basic Auth Publishing enabled under Configuration, General settings). On Linux, WebSockets are on by default, so Streamlit needs no extra setting.
3. Set the Startup Command under Configuration, Stack settings to: `python -m streamlit run app.py --server.port 8000 --server.address 0.0.0.0 --server.headless true`
4. Under Environment variables, add `SCM_DO_BUILD_DURING_DEPLOYMENT=1` and `GEMINI_API_KEY` with a key from https://aistudio.google.com/apikey. Optionally add `NAFAS_PASSCODE` to gate access.
5. Save and wait for the deployment. The first start takes a few minutes while the embedding model downloads (about 120 MB).

Every later push to `main` redeploys automatically. The current deployment went live on 2026-12-04 and passed the end-to-end checks in section 8; its link is in the Links section at the end of this file.

Configuration (environment variables): `GEMINI_API_KEY` (required), `NAFAS_GEMINI_MODEL`, `NAFAS_PROVIDER` (`gemini` or `ollama`), `NAFAS_MAX_QUESTIONS` (default 25 per session), `NAFAS_PASSCODE` (optional access code).

## 12. Limitations

- The knowledge base is unreviewed by clinicians and sourced from one file whose attribution is unverified. Most of its records are exam-question explanations, not patient information, and answers built from them inherit that limitation.
- The data is English only. Retrieval for Egyptian dialect depends on cross-lingual embeddings and a small keyword map, and is expected to be weaker than for Modern Standard Arabic and English.
- Off-topic rejection depends on a hand-set score threshold with a thin margin on some English queries, and safety rules are pattern-based.
- Generated answers have not been systematically evaluated and may contain errors.
- The Gemini free tier has request limits that can change, and Google may use free-tier prompts to improve its products. Users should not enter personal data.
- On Azure App Service the first visit after idle time is slow while the app restarts and loads the embedding model.

## 13. Roadmap

Clinician review and source verification of the knowledge base; Arabic source material; a larger evaluation set with passage-level relevance labels and answer-faithfulness scoring; threshold calibration; comparison of the int8 ONNX embeddings with the full model; reranking.

## 14. References

- Chen, J., Xiao, S., Zhang, P., Luo, K., Lian, D., Liu, Z. (2024). BGE M3-Embedding: Multi-Lingual, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation. arXiv:2402.03216.
- Lewis, P. et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. NeurIPS. arXiv:2005.11401.
- Johnson, J., Douze, M., Jegou, H. (2019). Billion-scale similarity search with GPUs. IEEE Transactions on Big Data. arXiv:1702.08734.
- Mayo Clinic, Diseases and Conditions: https://www.mayoclinic.org/diseases-conditions
- Google, Gemini API documentation: https://ai.google.dev/gemini-api/docs
- Wang, L. et al. (2024). Multilingual E5 Text Embeddings: A Technical Report. arXiv:2402.05672.
- Microsoft Azure App Service documentation: https://learn.microsoft.com/azure/app-service/

## Disclaimer

Nafas provides general health information and is not a substitute for professional medical advice, diagnosis, or treatment. In an emergency, contact local emergency services.

## Links

- Live demo: https://nafas-chatbot-fdc6fuejbpcvffee.italynorth-01.azurewebsites.net
- GitHub repository: https://github.com/Mostafa-Mahmoud-Osman-Sdeak/chatbot2
- Architecture diagram (GitDiagram): https://gitdiagram.com/Mostafa-Mahmoud-Osman-Sdeak/chatbot2
- DiagnoTech Model 1 (clinical/symptom ML), companion graduation-project model: https://github.com/Mostafa-Mahmoud-Osman-Sdeak/DiagnoTech-Model1-Clinical-ML
- DiagnoTech Model 1 live demo: https://diagnotech-model-1-exehhheschgrdue8.italynorth-01.azurewebsites.net
- DiagnoTech Model 2 (chest X-ray AI), the companion graduation-project model: https://github.com/Mostafa-Mahmoud-Osman-Sdeak/DiagnoTech-Model-2
- DiagnoTech Model 2 live API: https://diagnotech-model-2-b7cxe5hbgcd8c3e4.italynorth-01.azurewebsites.net
