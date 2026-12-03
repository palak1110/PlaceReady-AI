<div align="center">

# PlaceReady AI
### Intelligent Placement Readiness Agent

*Built for the **Ziro AI Agent Development Round***

[![Live App](https://img.shields.io/badge/Live_App-Streamlit_Cloud-0D9488?style=for-the-badge&logo=streamlit&logoColor=white)](https://yw2vxyehwdd7kc5kwpqpyt.streamlit.app/)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-1E3A8A?style=for-the-badge&logo=python&logoColor=white)](#technology-stack)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-0F172A?style=for-the-badge)](#architecture)
[![Groq](https://img.shields.io/badge/LLM-openai%2Fgpt--oss--120b-0D9488?style=for-the-badge)](#technology-stack)
[![Tests](https://img.shields.io/badge/Pytest-27_Passed-16A34A?style=for-the-badge&logo=pytest&logoColor=white)](#documentation--verification)

**Live Application:** https://yw2vxyehwdd7kc5kwpqpyt.streamlit.app/  
**Repository:** https://github.com/palak1110/PlaceReady-AI.git

[Key Features](#key-features) · [Architecture](#architecture) · [Local Setup](#local-installation--setup) · [Streamlit Deploy](#deploying-to-streamlit-community-cloud) · [Safe Failures](#verified-safe-failure-cases) · [Verification](#documentation--verification)

</div>

---

**PlaceReady AI** helps final-year engineering students and campus placement officers objectively compare a plain-text student resume against a target software job description—without hallucinated scores, fabricated qualifications, or invented tutorial links.

---

## Key Features

- **7-Node LangGraph Workflow:** Modular orchestration across input validation, LLM extraction, deterministic evidence auditing, deterministic rubric scoring, personalized preparation, curated resource generation, and final report compilation.
- **API-Optimized (Max 2 LLM Calls per Analysis):** Uses Groq's `openai/gpt-oss-120b` with strict structured JSON schemas and Pydantic v2 validation for semantic extraction & coaching, while all validation, scoring, and URL generation run deterministically in Python.
- **Personalized 7-Day Roadmap & 5 Interview Questions:** Prioritizes mandatory skill gaps ahead of optional/preferred skills, with interactive Streamlit checkboxes and 5 tailored technical interview questions grounded in the student's projects and gaps.
- **PDF & Markdown Report Export:** Downloadable formatted PDF (`.pdf`) containing all score breakdown and skill comparison table columns, proper page breaks, and Markdown (`.md`) export.
- **Curated Free Learning Search Links:** URL-encoded Google and YouTube search queries for official documentation and free tutorials—never fabricated deep URLs.
- **Security & Privacy First:** Treats resumes and job descriptions as untrusted data, detects/ignores prompt-injection attacks, never stores resumes permanently, displays a pre-transmission privacy notice, and fails safely without fake scores if the API errors.

### Evidence-Based Skill Classification (4 Tiers)

Every normalized, deduplicated job requirement is classified strictly into one of four tiers:

| Classification Tier | Meaning | Scoring Credit |
|---|---|---:|
| **Demonstrated** | Direct project proof on the resume | **100%** |
| **Related or indirect evidence** | Related tooling (e.g., MySQL, PostgreSQL, or JPA for SQL) without falsely proving advanced SQL mastery | **60%** |
| **Mentioned without project evidence** | Listed in skills/coursework without project proof | **50%** |
| **Missing** | No direct, related, or mentioned evidence | **0%** |

### Deterministic Normalized Rubric (100 Marks)

| Category | Base Marks | Normalization Rule |
|---|---:|---|
| Core Technical Skills | **40** | Automatically normalizes inapplicable categories to 100 |
| Project Evidence | **25** | Backed by concrete resume projects |
| Framework Knowledge | **20** | Automatically normalizes inapplicable categories to 100 |
| Technical Fundamentals | **10** | Automatically normalizes inapplicable categories to 100 |
| Preferred Skills | **5** | Automatically normalizes inapplicable categories to 100 |

> [!NOTE]
> The dashboard displays a transparent breakdown with an explicit disclaimer that the score measures **resume alignment, not hiring probability**.

---

## Technology Stack

| Layer | Technology |
|---|---|
| **Language** | Python 3.12 |
| **Agent Orchestration** | LangGraph (`langgraph`) |
| **LLM Inference** | Groq Python SDK (`groq`) — Model: `openai/gpt-oss-120b` |
| **Frontend** | Streamlit (`streamlit`) + Plotly (`plotly`) |
| **Validation** | Pydantic v2 (`pydantic`) |
| **Environment Management** | `python-dotenv` |
| **Testing** | `pytest` |

---

## Architecture

```mermaid
flowchart LR
    A[Node 1: Input Validation] -->|Valid| B[Node 2: Resume & JD Analysis - LLM #1]
    A -->|Invalid| X[Safe Exit: 0 LLM Calls]
    B --> C[Node 3: Skill Gap & Evidence Audit]
    C --> D[Node 4: Deterministic Scoring 40/20/25/10/5]
    D --> E[Node 5: 7-Day Plan & 5 Questions - LLM #2]
    E --> F[Node 6: URL-Encoded Resource Links]
    F --> G[Node 7: Final Report & Markdown Export]
```

See [docs/architecture.md](docs/architecture.md) for the full architectural breakdown.

---

## Project Structure

<details open>
<summary><strong>Explore Repository Files</strong></summary>

```text
PlaceReady-AI/
├── app.py                     # Responsive Streamlit frontend (Navy / White / Teal theme)
├── agent.py                   # 7-node LangGraph workflow & Groq structured output calls
├── scoring.py                 # Deterministic 0-100 rubric scoring & category normalization
├── schemas.py                 # Pydantic v2 models & Groq strict JSON schema builder
├── prompts.py                 # Untrusted-input XML wrapping & system prompts
├── resources.py               # URL-encoded official docs & free tutorial search generator
├── requirements.txt           # Python dependencies
├── .env.example               # Environment variable template
├── .gitignore                 # Excludes .env, secrets.toml, .venv, caches
├── .streamlit/
│   └── config.toml            # Streamlit theme & server configuration
├── samples/
│   ├── resume.txt             # Sample final-year CS student resume
│   └── job_description.txt    # Sample SDE Backend / Full-Stack JD
├── tests/
│   ├── test_scoring.py        # Deterministic scoring, gap scenarios & normalization tests
│   ├── test_validation.py     # Validation, prompt injection & URL-encoding tests
│   └── test_agent.py          # End-to-end LangGraph & safe API failure tests
└── docs/
    ├── architecture.md        # Detailed system design & Mermaid diagram
    ├── testing_report.md      # Automated & live verification test report
    └── demo_video_script.md   # 2-3 minute walkthrough script
```

</details>

---

## Local Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/palak1110/PlaceReady-AI.git
cd PlaceReady-AI
```

### 2. Create & Activate a Python 3.12 Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
python -m pip install -r requirements.txt
```

### 4. Configure Your Free-Tier Groq API Key
Create a `.env` file from the example template:
```bash
cp .env.example .env
```
Edit `.env` and add your free Groq API key (from [console.groq.com](https://console.groq.com)):
```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-120b
```
*(Both `.env` and `.streamlit/secrets.toml` are listed in `.gitignore` and must never be committed.)*

### 5. Run Automated Tests
```bash
python -m pytest -v
```

### 6. Launch the Streamlit Application
```bash
python -m streamlit run app.py
```
Open `http://localhost:8501` in your browser, click **Load Sample Data** (or paste your own resume and job description), and click **Analyze Readiness**.

---

## Deploying to Streamlit Community Cloud

1. Push this repository to a **public GitHub repository** (verify `.env` and `.streamlit/secrets.toml` are **not** tracked).
2. Sign in to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your repository (`palak1110/PlaceReady-AI`), branch (`master`), and main file path (`app.py`).
4. Under **Advanced settings**, select **Python 3.12** and add your secret in **Secrets**:
   ```toml
   GROQ_API_KEY = "your_groq_api_key_here"
   GROQ_MODEL = "openai/gpt-oss-120b"
   ```
5. Click **Deploy**.

---

## Verified Safe Failure Cases

From [docs/testing_report.md](docs/testing_report.md), PlaceReady AI is verified to fail safely without fabricating scores or hallucinating evidence:

| Failure Scenario | Error Code | Verified Safe Behavior |
|---|---|---|
| **Empty / Insufficient / Irrelevant Input** | `VALIDATION_ERROR` | Empty resumes or non-technical job descriptions (e.g., a baking recipe) are rejected deterministically at Node 1, consuming **0 Groq LLM calls** and producing no score. |
| **Malformed AI Output & Groq API Failures** | `MALFORMED_RESPONSE`, `RATE_LIMIT`, `API_STATUS_ERROR` | Invalid JSON responses, HTTP `429` rate/quota limits, and HTTP `503` service errors halt the LangGraph workflow cleanly with `readiness_score is None` and an actionable error banner—never a fallback or fake score. |
| **Prompt Injection Defense** | `injection_detected=True` | Embedded override instructions and spoofed `</UNTRUSTED_RESUME>` delimiter tags are flagged with a warning, sanitized, and ignored by both LLM extraction and deterministic scoring. |

---

## Known Limitations

- **Plain-Text Inputs Only:** Accepts pasted plain-text resumes and job descriptions; direct `.pdf` or `.docx` resume file upload/parsing is not yet supported.
- **Groq Free-Tier Quota & Latency:** Running on the free tier of `openai/gpt-oss-120b` is subject to Groq's per-minute (TPM/RPM) and daily (TPD) rate limits during rapid consecutive analyses.
- **Engineering & Tech Role Scope:** Node 1 domain validation intentionally filters out non-technical / non-software roles and very short snippets (< 20 resume words / < 15 JD words).
- **Alignment Metric, Not Hiring Guarantee:** The 0–100 score measures verifiable resume-to-JD alignment in the submitted text, not live coding ability, interview performance, or hiring probability.
- **Automated Browser Tooling:** Local automated UI verification used Streamlit's headless `AppTest` framework alongside live manual deployment verification because `chrome_devtools` MCP was not enabled in the development environment.

---

## Documentation & Verification

- **Automated Test Suite (`python -m pytest -v`):** **27 passed** covering scoring, normalization, exact breakdown summation, canonical deduplication, SQL/ORM indirect evidence, mandatory-first roadmap ordering, multi-role evaluation (Backend Developer, Data Analyst, Data Engineer, Frontend Developer), PDF table export, prompt injection, empty inputs, malformed JSON, and Groq API failures.
- **Live Groq Multi-Role Verification (`openai/gpt-oss-120b`):** Exact category-sum parity (`sum_match=True`) and multi-page PDF exports verified end-to-end:

| Profile Tested | Readiness Score | Breakdown Sum == Total |
|---|---:|:---:|
| **Built-in Sample** (`samples/`) | `71.7 / 100` | Yes |
| **Backend Developer** | `56.2 / 100` | `True` |
| **Data Analyst** | `58.9 / 100` | `True` |
| **Data Engineer** | `75.0 / 100` | `True` |
| **Frontend Developer** | `60.4 / 100` | `True` |

### Project Docs
- [Architecture & Mermaid Diagram](docs/architecture.md)
- [Testing Report & Safe Failure Verification](docs/testing_report.md)
- [2–3 Minute Demo Video Script](docs/demo_video_script.md)
