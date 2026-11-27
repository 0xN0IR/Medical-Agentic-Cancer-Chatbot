# Project Changelog & Maintenance Guide

This document tracks all major changes made to the Cancer Support & Research Assistant codebase, the reason for each change, and instructions on how to update these settings in the future.

---

## 1. Summary of Changes Made

### A. Migration from OpenAI to Google Gemini API (`app/agent.py`, `app/knowledge.py`, `app/config.py`, `ingest.py`, `.env`)
- **What Changed:** Replaced OpenAI (`GPT-4.1-mini` and `text-embedding-3-small`) with Google Gemini (`gemini-3.5-flash-lite` for chat and `gemini-embedding-001` for vector embeddings).
- **Reason:** To eliminate paid OpenAI billing dependencies during academic development and clinical validation, leverage Google's free-tier API quota across team members, and improve native Indian language support.
- **How to Update in the Future:**
  1. Open `.env` and update `GEMINI_API_KEY` (and optional `GEMINI_CHAT_MODEL` or `GEMINI_EMBEDDING_MODEL` in `app/config.py`).
  2. Note: If the embedding model is ever changed, re-run `python ingest.py` so Pinecone vector dimensions match the new model.
  3. Restart the Uvicorn server.

### B. Dual-Namespace Pinecone Retrieval & PII Scrubbing (`ingest.py`, `app/knowledge.py`)
- **What Changed:** Configured Pinecone to store anonymized discussion threads in a `discussions` namespace and individual patient responses in a `replies` namespace (linked via `question_id`), while stripping usernames, emails, and URLs before indexing.
- **Reason:** To ensure real peer experiences are retrieved accurately without exposing any patient personally identifiable information (PII) in the cloud database.
- **How to Update in the Future:**
  1. Place new sanitized JSON discussion files inside `data/processed/`.
  2. Run `python ingest.py` in the terminal with the virtual environment active to embed and upsert new records into Pinecone.

### C. Multilingual & Transliterated Style-Lock Rules (`app/agent.py`)
- **What Changed:** Added strict language-matching instructions inside `SYSTEM_PROMPT` along with English query normalization for search tools.
- **Reason:** To allow patients to ask questions in English, native Indian scripts (Telugu, Malayalam, Hindi, Tamil), or transliterated styles (Tenglish, Manglish, Hinglish, Tanglish), while ensuring search tools always receive clean English queries and responses match the user's exact script without mixing languages.
- **How to Update in the Future:**
  1. Open `app/agent.py` and edit the `Multilingual & Transliterated Style-Lock Rule` section inside `SYSTEM_PROMPT`.
  2. Save the file (`Ctrl + S`) and restart the Uvicorn server.

### D. Centered Card Chat UI (`templates/index.html`, `static/style.css`, `static/app.js`)
- **What Changed:** Updated the frontend layout into a centered card interface with quick-start prompt chips, a medical disclaimer banner, and clickable source citation links below responses.
- **Reason:** To provide a clean, accessible, distraction-free interface suitable for clinical demonstrations and future mobile app adaptation.
- **How to Update in the Future:**
  1. Edit `templates/index.html` for layout/prompt chips, `static/style.css` for colors/spacing, or `static/app.js` for chat behavior.
  2. Save the files (`Ctrl + S`) and refresh the browser (`Ctrl + Shift + R`).

### E. Trusted Medical Domain Allowlist (`app/agent.py`)
- **What Changed:** Added an `include_domains` filter inside the `search_medical_web` function.
- **Reason:** To ensure that out-of-database medical queries only retrieve clinical facts from verified cancer institutions and peer-support organizations (`cancersupportcommunity.org`, `cancer.gov`, `cancer.org`, `mayoclinic.org`, `clevelandclinic.org`, `mskcc.org`, `hopkinsmedicine.org`, `nccn.org`, `nhs.uk`, and `macmillan.org.uk`).
- **How to Update in the Future:**
  1. Open `app/agent.py` and locate `search_medical_web`.
  2. Add or remove domain strings inside the `include_domains=[...]` list.
  3. Save the file (`Ctrl + S`) and restart the Uvicorn server.

### F. Dynamic Response Length Toggle (`app/config.py`, `app/agent.py`, `.env`)
- **What Changed:** Added a `response_mode` configuration setting (`concise` vs. `detailed`) that dynamically controls the LLM system prompt instructions.
- **Reason:**
  - `concise` mode produces a single 4–5 sentence paragraph for rapid clinical accuracy review by doctors at Caritas Multi-Speciality Hospital.
  - `detailed` mode produces full structured responses with headings, bullet points, and source citations for end-user patient support.
- **How to Update in the Future:**
  1. Open `.env` in the project root folder.
  2. Set `RESPONSE_MODE=concise` for doctor review or `RESPONSE_MODE=detailed` for full patient responses and make sure in config.py it matches (concise/detailed).
  3. Save `.env` (`Ctrl + S`) and restart the Uvicorn server (`Ctrl + C`, then `python -m uvicorn app.main:app --reload --port 8000`).

### G. Gemini API Timeout & Automatic Retry Protection (`app/agent.py`)
- **What Changed:** Added `max_retries=3` and `timeout=60` inside `_build_llm()` for `ChatGoogleGenerativeAI`.
- **Reason:** To prevent temporary Google API server timeouts (`504 DEADLINE_EXCEEDED`) from failing user queries or interrupting batch evaluations.
- **How to Update in the Future:**
  1. Open `app/agent.py` and locate `_build_llm()`.
  2. Adjust `max_retries` or `timeout` values if needed, then save (`Ctrl + S`).

### H. Batch Evaluation & Excel Report Generator (`evaluate_to_excel.py`, `requirements.txt`)
- **What Changed:** Created `evaluate_to_excel.py` and added `openpyxl` to `requirements.txt`.
- **Reason:** To automate testing categorized patient queries and export the generated responses and tool usage into `reports/caritas_doctor_evaluation.xlsx` for clinical and faculty review.
- **How to Update in the Future:**
  1. Ensure `RESPONSE_MODE=concise` is set in `.env`.
  2. Open `evaluate_to_excel.py` and update the `TEST_CASES` list with `(category, question)` pairs.
  3. Run `python evaluate_to_excel.py` in the terminal with the virtual environment active.
  4. Retrieve the generated report from `reports/caritas_doctor_evaluation.xlsx`.

### I. Pure-English Language Lock & Prompt Consolidation (`app/agent.py`)
- **What Changed:** Added a top-priority Pure-English Lock rule to `SYSTEM_PROMPT` and removed duplicate language-rule blocks.
- **Reason:** To stop Indian-language grammar words (such as Tenglish or Hinglish connectors) from leaking into answers when the user asks a question in standard English, while keeping native script and transliterated language locks intact.
- **How to Update in the Future:**
  1. Open `app/agent.py` and locate the `STRICT LANGUAGE LOCK (HIGHEST PRIORITY)` section inside `SYSTEM_PROMPT`.
  2. Edit the language rules if needed, save (`Ctrl + S`), and start a `+ New Chat` session in the UI to test.

### J. Explicit Section Template for Detailed Response Mode (`app/agent.py`)
- **What Changed:** Added explicit section headings and bullet-point formatting rules inside the `detailed` branch of `agent_node`.
- **Reason:** To ensure `RESPONSE_MODE=detailed` consistently produces structured, multi-section patient support responses rather than falling back to a single paragraph.
- **How to Update in the Future:**
  1. Open `app/agent.py` and edit the `else:` (`DETAILED (PATIENT SUPPORT)`) block inside `agent_node`.
  2. Save (`Ctrl + S`) and start a `+ New Chat` session in the UI to test.
---
### K. 20-Question Clinical Evaluation Dataset & ChatGPT Comparison Pipeline (`evaluate_to_excel.py`, `Sample qestions.xlsx`)
- **What Changed:** Updated `evaluate_to_excel.py` to load athira mam's 20 clinical/patient sample questions from `Sample qestions.xlsx` and generate a side-by-side Excel comparison sheet (`Our System Answer` vs. `ChatGPT Answer` vs. `Comparison`).
- **Reason:** To benchmark our RAG agent's grounded peer-community and clinical responses against standard ChatGPT outputs for faculty and Caritas doctor review.
- **How to Update in the Future:**
  1. Update questions in `Sample qestions.xlsx` (or `QUESTIONS` in `evaluate_to_excel.py`).
  2. Set `RESPONSE_MODE=concise` in `.env` and `app/config.py`, then run `python evaluate_to_excel.py`.

## 2. Team Synchronization Workflow (GitHub)

To keep local copies synchronized between team members:

1. **Before starting work:**
   ```bash
   git pull origin main
   ```
2. **After completing and testing changes:**
   ```bash
   git add .
   git commit -m "Clear description of changes"
   git push origin main
   ```
3. **Environment variables:** `.env` is excluded from GitHub for security. Whenever a new variable (such as `RESPONSE_MODE` or `GEMINI_API_KEY`) is added, update `.env` manually on each machine.