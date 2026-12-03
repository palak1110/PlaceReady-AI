# PlaceReady AI — Testing Report

**Environment:** Windows, Python `3.12.10` (`.venv`), `pytest 9.2.0`, `langgraph 1.2.25`, `groq 1.7.0`, `streamlit 1.68.0`, `pydantic 2.14.4`, `fpdf2 2.9.0`  
**Model Under Test:** `openai/gpt-oss-120b` (Groq Free Tier)

---

## 1. Automated Unit & Integration Test Suite (`pytest`)

Command executed after final code edits:
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

**Result:** **27 passed** (0 failed, 0 skipped).

| Test File | Test Case | Scenario Covered | Outcome |
|---|---|---|---|
| `tests/test_scoring.py` | `test_strong_candidate_scores_high` | Strong candidate with project-backed core, framework, fundamental, and preferred skills | **PASSED** |
| `tests/test_scoring.py` | `test_weak_candidate_scores_low` | Weak candidate missing core skills and having 0 projects | **PASSED** |
| `tests/test_scoring.py` | `test_missing_framework_knowledge_penalty` | Strong core/fundamentals but missing required frameworks | **PASSED** |
| `tests/test_scoring.py` | `test_missing_project_evidence_caps_score` | Skills listed without projects -> 50% skill credit, 0/25 project evidence | **PASSED** |
| `tests/test_scoring.py` | `test_normalization_when_categories_do_not_apply` | Inapplicable categories normalize remaining weights to exact 100.0 | **PASSED** |
| `tests/test_scoring.py` | `test_displayed_score_breakdown_sums_exactly_to_total_score` | Displayed 1-decimal category `earned_marks` sum exactly to displayed `total_score` | **PASSED** |
| `tests/test_scoring.py` | `test_related_or_indirect_evidence_partial_credit` | `Related or indirect evidence` earns partial credit below `Demonstrated` and above `Mentioned` | **PASSED** |
| `tests/test_validation.py` | `test_empty_resume_rejected` | Empty / whitespace-only resume rejected at Node 1 | **PASSED** |
| `tests/test_validation.py` | `test_invalid_job_description_rejected` | Non-technical text (baking recipe) rejected at Node 1 | **PASSED** |
| `tests/test_validation.py` | `test_insufficient_resume_rejected` | Too-short resume rejected before any LLM call | **PASSED** |
| `tests/test_validation.py` | `test_prompt_injection_detected_and_neutralized` | Spoofed XML tags & override commands flagged and neutralized | **PASSED** |
| `tests/test_validation.py` | `test_resource_urls_are_encoded_search_queries` | URL-encoded Google & YouTube search links generated cleanly | **PASSED** |
| `tests/test_agent.py` | `test_full_agent_workflow_uses_two_llm_calls_and_produces_report` | Full 7-node LangGraph execution uses exactly 2 LLM calls, 7 days, 5 questions, Markdown export | **PASSED** |
| `tests/test_agent.py` | `test_node3_downgrades_unproven_demonstrated_claim_when_no_projects` | Node 3 deterministically downgrades unbacked `Demonstrated` claims when 0 projects exist | **PASSED** |
| `tests/test_agent.py` | `test_malformed_ai_response_fails_safely_without_fake_score` | Malformed JSON from Groq halts safely with `MALFORMED_RESPONSE` and no score | **PASSED** |
| `tests/test_agent.py` | `test_rate_limit_or_api_failure_handled_gracefully` | Persistent Groq HTTP `429 RateLimitError` halts safely after retry with `RATE_LIMIT` and no score | **PASSED** |
| `tests/test_agent.py` | `test_json_validate_failed_falls_back_to_json_object` | Intermittent HTTP `400 json_validate_failed` recovers cleanly via `json_object` fallback | **PASSED** |
| `tests/test_agent.py` | `test_render_pdf_report_produces_valid_pdf_bytes` | PDF export renders all rubric & skill table columns, multi-page footers (`Page 2 of`), and Unicode punctuation cleanly | **PASSED** |
| `tests/test_agent.py` | `test_deduplicate_normalized_job_requirements_across_categories` | Normalized duplicates (`Spring Boot` / `SpringBoot` / `spring-boot`) across categories collapse into a single requirement | **PASSED** |
| `tests/test_agent.py` | `test_mysql_postgresql_jpa_counts_as_related_evidence_for_sql` | `MySQL`/`PostgreSQL`/`JPA` experience maps to `Related or indirect evidence` for `SQL` without auto-proving advanced SQL | **PASSED** |
| `tests/test_agent.py` | `test_seven_day_roadmap_prioritizes_mandatory_gaps_before_optional` | Mandatory skill gaps deterministically precede optional/preferred-only roadmap days | **PASSED** |
| `tests/test_agent.py` | `test_multi_role_validation_and_workflow` (4 parameterized roles) | Backend Developer, Data Analyst, Data Engineer, and Frontend Developer all validate and complete end-to-end | **PASSED** |
| `tests/test_agent.py` | `test_groq_api_status_error_fails_safely` | Groq HTTP `503 APIStatusError` halts safely with `API_STATUS_ERROR` and no fake score | **PASSED** |
| `tests/test_agent.py` | `test_invalid_inputs_short_circuit_with_zero_llm_calls` | Empty input short-circuits at Node 1 with 0 Groq API calls | **PASSED** |

---

## 2. Live Groq Integration Across Multiple Job Roles (`openai/gpt-oss-120b`)

Executed live end-to-end runs through `run_placement_analysis` + `render_pdf_report`:

| Target Role | Readiness Score | Breakdown Sum == Total | Demonstrated | Related / Indirect | Mentioned Only | Missing | PDF Size |
|---|---:|:---:|---:|---:|---:|---:|---:|
| **Sample SDE Backend/Full-Stack** (`samples/`) | `71.7 / 100` | Yes | 6 | 1 | 5 | 2 | Validated in `AppTest` |
| **Backend Developer (Graduate)** | `56.2 / 100` | `True` | 2 | 1 | 4 | 2 | `10,419 bytes` |
| **Data Analyst (Entry Level)** | `58.9 / 100` | `True` | 3 | 0 | 3 | 1 | `9,188 bytes` |
| **Data Engineer (Graduate)** | `75.0 / 100` | `True` | 4 | 2 | 1 | 2 | `11,119 bytes` |
| **Frontend Developer (Junior)** | `60.4 / 100` | `True` | 3 | 1 | 3 | 2 | `9,124 bytes` |

---

## 3. Streamlit UI Verification (`streamlit.testing.v1.AppTest`)

- **Landing & Sample Load**: Rendered minimal navy/white/teal UI and loaded `samples/resume.txt` + `samples/job_description.txt`.
- **Live Sample Analysis**: Displayed `Readiness Alignment: 71.7 / 100`, `Demonstrated: 6`, `Related Evidence: 1` (PostgreSQL recognized as indirect SQL evidence rather than full SQL mastery), `Mentioned Only: 5`, `Missing: 2`, `7` roadmap checkboxes, `12` expanders (`7` days + `5` questions), and both `.pdf` and `.md` download buttons.
- **Browser Note**: `chrome_devtools` MCP was not enabled in this environment, so UI interactions were verified programmatically via `streamlit.testing.v1.AppTest`.

---

## 4. Safe Failure Verification Summary

- **Empty / Insufficient / Irrelevant Input**: Rejected deterministically in Node 1 (`VALIDATION_ERROR`), consuming **0 Groq LLM calls** and producing no score.
- **Malformed AI Output, HTTP 429 Rate Limit, HTTP 503 API Error**: Halts graph execution cleanly (`MALFORMED_RESPONSE`, `RATE_LIMIT`, `API_STATUS_ERROR`) with `readiness_score is None` (never fabricates a fallback score).
- **Prompt Injection**: Embedded override instructions and spoofed `</UNTRUSTED_RESUME>` tags are flagged with a warning, sanitized, and ignored by analysis and deterministic scoring.
