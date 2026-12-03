# PlaceReady AI — Architecture Documentation

## Overview

**PlaceReady AI** is a 7-node LangGraph agent designed to help final-year engineering students evaluate their plain-text resumes against target software job descriptions without hallucinated scores, fabricated qualifications, or invented URLs.

The architecture strictly separates **semantic language understanding** (at most **2 Groq LLM calls** using `openai/gpt-oss-120b` with Pydantic-validated strict JSON outputs) from **deterministic engineering logic** (input validation, evidence auditing, rubric scoring, and URL-encoded search query generation).

---

## System Workflow Diagram (Mermaid)

```mermaid
flowchart TD
    UI["Streamlit Frontend (app.py)"] --> N1

    subgraph LG["LangGraph 7-Node StateGraph (agent.py)"]
        N1["Node 1: validate_inputs<br/>(Pure Python — Empty, Irrelevant & Injection Check)"]
        N1 -->|Invalid| E1["Safe Exit (No LLM Calls)"]
        N1 -->|Valid| N2["Node 2: analyze_resume_and_jd<br/>(Groq LLM Call #1 — Strict JSON Schema)"]
        N2 -->|API / JSON Error| E2["Safe Failure (No Fake Score)"]
        N2 -->|Validated| N3["Node 3: skill_gap_analysis<br/>(Deterministic Evidence Audit)"]
        N3 --> N4["Node 4: score_readiness<br/>(Pure Python Rubric: 40/20/25/10/5)"]
        N4 --> N5["Node 5: personalize_preparation<br/>(Groq LLM Call #2 — 7-Day Plan + 5 Questions)"]
        N5 -->|API / JSON Error| E3["Safe Failure (No Fake Score)"]
        N5 -->|Validated| N6["Node 6: generate_resources<br/>(Pure Python URL-Encoded Search Links)"]
        N6 --> N7["Node 7: compile_final_report<br/>(Structured Report + Markdown Export)"]
    end

    N7 --> DASH["Interactive Dashboard + .md Download"]
```

---

## Node-by-Node Responsibilities

| Node | Execution Type | Purpose | Key Safeguard |
|---|---|---|---|
| **Node 1: `validate_inputs`** | Deterministic Python | Checks non-empty inputs, minimum length, technical domain signals, and prompt-injection patterns. | Short-circuits invalid inputs with 0 LLM calls; neutralizes spoofed XML delimiters. |
| **Node 2: `analyze_resume_and_jd`** | Groq LLM Call #1 (`openai/gpt-oss-120b`) | Extracts resume skills, frameworks, projects, coursework, and JD mandatory/preferred requirements with verbatim quotes. | Wraps inputs inside `<UNTRUSTED_RESUME>` and `<UNTRUSTED_JOB_DESCRIPTION>`; enforces strict JSON schema + Pydantic validation. |
| **Node 3: `skill_gap_analysis`** | Deterministic Python | Verifies each assessment against extracted projects and classifies into *Demonstrated*, *Mentioned without project evidence*, or *Missing*. | Downgrades any `Demonstrated` claim that lacks a verified project reference. |
| **Node 4: `score_readiness`** | Deterministic Python (`scoring.py`) | Calculates the 0–100 alignment score across Core (40), Framework (20), Project Evidence (25), Fundamentals (10), and Preferred (5). | Proportionally normalizes inapplicable categories to 100; LLM never touches the score. |
| **Node 5: `personalize_preparation`** | Groq LLM Call #2 (`openai/gpt-oss-120b`) | Generates exactly 7 days of targeted revision exercises and exactly 5 project/gap-specific interview questions. | Pydantic validators enforce exact lengths (`7` days, `5` questions). |
| **Node 6: `generate_resources`** | Deterministic Python (`resources.py`) | Creates URL-encoded Google & YouTube search links for official documentation and free tutorials for every gap. | Uses `urllib.parse.quote_plus`; never fabricates direct tutorial URLs. |
| **Node 7: `compile_final_report`** | Deterministic Python | Combines all verified Pydantic models into `PlacementReadinessReport` and builds a downloadable Markdown report. | Includes explicit score interpretation disclaimer. |

---

## Security & API Optimization Design

1. **At Most 2 LLM Calls per Analysis**: Extraction + initial evidence mapping happen in Call #1, while the 7-day roadmap + 5 interview questions happen in Call #2. Validation, auditing, scoring, resource link generation, and Markdown compilation are 100% Python.
2. **Untrusted Data Isolation**: Both user inputs are treated as untrusted text, scanned for injection commands, wrapped in explicit XML delimiters, and ignored as instructions by the system prompt.
3. **Zero Permanent Storage**: Resumes live strictly in Streamlit `session_state` memory for the active session and are never written to a database or log file.
4. **Safe Failure Guarantee**: Rate limits (`429`), authentication failures (`401`), network timeouts, or malformed JSON outputs halt the graph cleanly and never display a fabricated readiness score.
