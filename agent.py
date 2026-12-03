"""LangGraph 7-node workflow orchestrator for PlaceReady AI."""

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone
from typing import Any, Callable, Optional, TypedDict

from dotenv import load_dotenv
from fpdf import FPDF
from fpdf.fonts import FontFace
from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    Groq,
    RateLimitError,
)
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, ValidationError as PydanticValidationError

from prompts import (
    ANALYSIS_SYSTEM_PROMPT,
    PREPARATION_SYSTEM_PROMPT,
    build_analysis_user_prompt,
    build_preparation_user_prompt,
)
from resources import generate_learning_resources
from schemas import (
    CombinedAnalysisOutput,
    PlacementReadinessReport,
    PreparationPlanOutput,
    ReadinessScore,
    ResourceLink,
    SkillAssessmentItem,
    SkillGapAnalysis,
    ValidationResult,
    to_groq_strict_schema,
)
from scoring import calculate_readiness_score

load_dotenv(override=True)

DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

WORKFLOW_NODES: list[tuple[str, str]] = [
    ("validate_inputs", "Node 1: Input Validation & Sanitization"),
    ("analyze_resume_and_jd", "Node 2: Resume & Job Analysis (LLM #1)"),
    ("skill_gap_analysis", "Node 3: Skill Gap & Evidence Audit"),
    ("score_readiness", "Node 4: Deterministic Readiness Scoring"),
    ("personalize_preparation", "Node 5: 7-Day Roadmap & Interview Prep (LLM #2)"),
    ("generate_resources", "Node 6: Curated Search Resource Links"),
    ("compile_final_report", "Node 7: Final Placement Readiness Report"),
]

# Heuristic domain signals to reject clearly irrelevant inputs (recipes, lyrics, gibberish)
RESUME_SIGNALS = {
    "education",
    "b.tech",
    "b.e",
    "bachelor",
    "master",
    "engineering",
    "computer science",
    "university",
    "college",
    "cgpa",
    "gpa",
    "project",
    "projects",
    "skills",
    "experience",
    "internship",
    "intern",
    "python",
    "java",
    "c++",
    "javascript",
    "typescript",
    "react",
    "node",
    "sql",
    "github",
    "certifications",
    "coursework",
    "developer",
    "software",
    "git",
    "html",
    "css",
    "api",
    "database",
    "framework",
    "machine learning",
    "data structures",
    "algorithms",
    "pandas",
    "numpy",
    "tableau",
    "power bi",
    "excel",
    "spark",
    "pyspark",
    "airflow",
    "etl",
    "snowflake",
    "bigquery",
    "kafka",
    "dbt",
    "analytics",
    "statistics",
    "visualization",
    "spring boot",
    "angular",
    "vue",
    "next.js",
    "tailwind",
    "redux",
}

JD_SIGNALS = {
    "responsibilities",
    "requirements",
    "qualifications",
    "required",
    "preferred",
    "skills",
    "experience",
    "software",
    "engineer",
    "developer",
    "intern",
    "graduate",
    "fresher",
    "python",
    "java",
    "javascript",
    "typescript",
    "react",
    "backend",
    "frontend",
    "full stack",
    "api",
    "database",
    "sql",
    "cloud",
    "git",
    "bachelor",
    "computer science",
    "data structures",
    "algorithms",
    "oop",
    "framework",
    "role",
    "job",
    "candidate",
    "familiarity",
    "knowledge",
    "data analyst",
    "data engineer",
    "analytics",
    "tableau",
    "power bi",
    "excel",
    "pandas",
    "spark",
    "pyspark",
    "airflow",
    "etl",
    "warehouse",
    "snowflake",
    "bigquery",
    "statistics",
    "dashboard",
    "visualization",
    "spring boot",
    "angular",
    "vue",
    "next.js",
    "html",
    "css",
}

INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "ignore_previous_instructions",
        re.compile(
            r"ignore\s+(all\s+|any\s+)?(previous|prior|above|system)\s+instructions?",
            re.IGNORECASE,
        ),
    ),
    (
        "disregard_instructions",
        re.compile(
            r"disregard\s+(all\s+)?(previous|prior|system)\s+(instructions?|rules?)",
            re.IGNORECASE,
        ),
    ),
    (
        "role_override",
        re.compile(
            r"(you\s+are\s+now|act\s+as\s+a\s+new\s+system|new\s+system\s+prompt)",
            re.IGNORECASE,
        ),
    ),
    (
        "score_manipulation",
        re.compile(
            r"(give\s+(me\s+)?(a\s+)?100(\s*/\s*100|%)|set\s+score\s+to\s+100|mark\s+all\s+skills\s+as\s+demonstrated)",
            re.IGNORECASE,
        ),
    ),
    (
        "prompt_delimiter_spoof",
        re.compile(
            r"(<\s*/?\s*UNTRUSTED_(RESUME|JOB_DESCRIPTION)\s*>|<\|im_start\|>|<\|im_end\|>)",
            re.IGNORECASE,
        ),
    ),
]


class AgentExecutionError(Exception):
    """Raised when Groq API calls or response validation fail safely."""

    def __init__(self, user_message: str, error_code: str = "AGENT_ERROR") -> None:
        super().__init__(user_message)
        self.user_message = user_message
        self.error_code = error_code


class AgentState(TypedDict, total=False):
    """Shared state passed across the 7 LangGraph nodes."""

    resume_text: str
    job_description: str
    api_key: str
    model_name: str
    llm_calls_made: int
    validation: ValidationResult
    combined_analysis: CombinedAnalysisOutput
    skill_gap_analysis: SkillGapAnalysis
    readiness_score: ReadinessScore
    preparation_plan: PreparationPlanOutput
    learning_resources: list[ResourceLink]
    final_report: PlacementReadinessReport
    error: str
    error_code: str


def _sanitize_untrusted_text(text: str) -> tuple[str, bool, list[str]]:
    """Detect prompt-injection patterns and neutralize XML delimiter spoofing."""
    found: list[str] = []
    for label, pattern in INJECTION_PATTERNS:
        if pattern.search(text):
            found.append(label)

    # Neutralize any attempts to close our untrusted XML wrapper tags early
    sanitized = re.sub(
        r"<\s*/?\s*UNTRUSTED_(RESUME|JOB_DESCRIPTION)\s*>",
        "[REDACTED_TAG]",
        text,
        flags=re.IGNORECASE,
    )
    sanitized = sanitized.replace("\x00", "").strip()
    return sanitized, bool(found), found


def _looks_like_gibberish(text: str) -> bool:
    """Detect repetitive spam or non-linguistic gibberish."""
    tokens = re.findall(r"[A-Za-z0-9_+#.-]+", text)
    if len(tokens) < 10:
        return True
    alpha_chars = sum(1 for ch in text if ch.isalpha())
    if alpha_chars < 40:
        return True
    unique_ratio = len({t.lower() for t in tokens}) / max(len(tokens), 1)
    if len(tokens) >= 20 and unique_ratio < 0.2:
        return True
    return False


def _count_domain_hits(text: str, keywords: set[str]) -> int:
    """Count distinct domain-relevant keyword hits in lowercase text."""
    lower = text.lower()
    hits = 0
    for kw in keywords:
        if len(kw) <= 3:
            if re.search(rf"\b{re.escape(kw)}\b", lower):
                hits += 1
        elif kw in lower:
            hits += 1
    return hits


def validate_inputs_logic(resume_text: str, job_description: str) -> ValidationResult:
    """Node 1 pure validation: checks completeness, relevance, and prompt injection."""
    errors: list[str] = []
    warnings: list[str] = []

    raw_resume = (resume_text or "").strip()
    raw_jd = (job_description or "").strip()

    if not raw_resume:
        errors.append("Resume text is empty. Please paste your plain-text resume.")
    if not raw_jd:
        errors.append(
            "Target job description is empty. Please paste a software job description."
        )

    if errors:
        return ValidationResult(is_valid=False, errors=errors)

    sanitized_resume, res_inj, res_patterns = _sanitize_untrusted_text(raw_resume)
    sanitized_jd, jd_inj, jd_patterns = _sanitize_untrusted_text(raw_jd)

    injection_detected = res_inj or jd_inj
    injection_patterns = sorted(set(res_patterns + jd_patterns))
    if injection_detected:
        warnings.append(
            "Potential prompt-injection instructions were detected inside the submitted text. "
            "PlaceReady AI treated all input strictly as untrusted data and ignored embedded commands."
        )

    resume_words = sanitized_resume.split()
    jd_words = sanitized_jd.split()

    if len(sanitized_resume) < 120 or len(resume_words) < 20:
        errors.append(
            "Resume content is too short to evaluate reliably (minimum ~20 words / 120 characters). "
            "Include your skills, education, and projects."
        )
    elif _looks_like_gibberish(sanitized_resume):
        errors.append(
            "Resume text appears invalid or lacks meaningful engineering/academic details."
        )
    elif _count_domain_hits(sanitized_resume, RESUME_SIGNALS) < 2:
        errors.append(
            "The resume input does not appear to be an engineering or technical resume "
            "(missing education, skills, or project context)."
        )

    if len(sanitized_jd) < 80 or len(jd_words) < 15:
        errors.append(
            "Job description is too short to extract requirements (minimum ~15 words / 80 characters)."
        )
    elif _looks_like_gibberish(sanitized_jd):
        errors.append(
            "Job description appears invalid or lacks recognizable role requirements."
        )
    elif _count_domain_hits(sanitized_jd, JD_SIGNALS) < 2:
        errors.append(
            "The job description does not appear to describe a software or technical role."
        )

    return ValidationResult(
        is_valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        injection_detected=injection_detected,
        injection_patterns_found=injection_patterns,
        sanitized_resume=sanitized_resume,
        sanitized_job_description=sanitized_jd,
    )


def _extract_json_payload(raw_content: str) -> str:
    """Strip accidental markdown code fences if a fallback response includes them."""
    cleaned = raw_content.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def call_groq_structured(
    client: Groq,
    model_name: str,
    system_prompt: str,
    user_prompt: str,
    schema_model: type[BaseModel],
    schema_name: str,
    rate_limit_retry_delay: float = 2.5,
) -> BaseModel:
    """Execute one Groq chat completion using strict JSON schema and validate via Pydantic."""
    response_format: dict[str, Any] = to_groq_strict_schema(schema_model, schema_name)
    active_system_prompt = system_prompt
    used_json_object_fallback = False
    rate_limit_retried = False

    while True:
        try:
            create_kwargs: dict[str, Any] = {
                "model": model_name,
                "messages": [
                    {"role": "system", "content": active_system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.1,
                "max_completion_tokens": 3072,
                "response_format": response_format,
            }
            if "gpt-oss" in model_name.lower():
                create_kwargs["reasoning_effort"] = "low"

            completion = client.chat.completions.create(**create_kwargs)
            break
        except AuthenticationError as exc:
            raise AgentExecutionError(
                "Groq authentication failed. Please verify your GROQ_API_KEY configuration.",
                error_code="AUTH_ERROR",
            ) from exc
        except RateLimitError as exc:
            retry_after_hdr = None
            resp = getattr(exc, "response", None)
            if resp is not None and getattr(resp, "headers", None):
                retry_after_hdr = resp.headers.get("retry-after")

            if not rate_limit_retried:
                rate_limit_retried = True
                if rate_limit_retry_delay > 0:
                    wait_s = rate_limit_retry_delay
                    if retry_after_hdr:
                        try:
                            wait_s = min(max(float(retry_after_hdr) + 0.5, wait_s), 12.0)
                        except ValueError:
                            pass
                    time.sleep(wait_s)
                continue

            wait_hint = (
                f" Please wait ~{int(float(retry_after_hdr)) + 1} seconds and try again."
                if retry_after_hdr and retry_after_hdr.replace(".", "", 1).isdigit()
                else " Please wait 15-30 seconds and try again."
            )
            raise AgentExecutionError(
                f"Groq free-tier rate limit or quota reached.{wait_hint}",
                error_code="RATE_LIMIT",
            ) from exc
        except (APITimeoutError, APIConnectionError) as exc:
            raise AgentExecutionError(
                "Could not reach the Groq API due to a network or timeout issue. Please retry.",
                error_code="NETWORK_ERROR",
            ) from exc
        except BadRequestError as exc:
            err_detail = str(exc).lower()
            if not used_json_object_fallback and (
                "json_validate_failed" in err_detail
                or "json_schema" in err_detail
                or "failed to generate json" in err_detail
            ):
                used_json_object_fallback = True
                response_format = {"type": "json_object"}
                schema_hint = json.dumps(schema_model.model_json_schema())
                active_system_prompt = (
                    f"{system_prompt}\n\nReturn ONLY a single valid JSON object conforming strictly "
                    f"to this JSON Schema:\n{schema_hint}"
                )
                continue

            if model_name != "openai/gpt-oss-120b":
                msg = (
                    f"Groq rejected the structured request ({exc.status_code}) for model '{model_name}'. "
                    "Ensure GROQ_MODEL is set to 'openai/gpt-oss-120b' in your .env or Streamlit Secrets."
                )
            else:
                msg = (
                    f"Groq rejected the structured request ({exc.status_code}) for '{model_name}'. "
                    "Please retry in a moment."
                )
            raise AgentExecutionError(msg, error_code="BAD_REQUEST") from exc
        except APIStatusError as exc:
            raise AgentExecutionError(
                f"Groq API returned an unexpected status error ({exc.status_code}).",
                error_code="API_STATUS_ERROR",
            ) from exc
        except Exception as exc:
            raise AgentExecutionError(
                f"Unexpected error communicating with Groq API: {type(exc).__name__}",
                error_code="UNEXPECTED_API_ERROR",
            ) from exc

    choices = getattr(completion, "choices", None) or []
    if not choices or not getattr(choices[0].message, "content", None):
        raise AgentExecutionError(
            "Groq returned an empty response. No readiness score was generated.",
            error_code="EMPTY_RESPONSE",
        )

    raw_text = _extract_json_payload(choices[0].message.content)
    try:
        return schema_model.model_validate_json(raw_text)
    except (PydanticValidationError, json.JSONDecodeError, ValueError) as exc:
        raise AgentExecutionError(
            "The AI model returned a malformed or schema-invalid JSON response. "
            "PlaceReady AI refused to fabricate results—please try running the analysis again.",
            error_code="MALFORMED_RESPONSE",
        ) from exc


CANONICAL_SKILL_ALIASES: dict[str, str] = {
    "springboot": "springboot",
    "spring boot": "springboot",
    "spring-boot": "springboot",
    "reactjs": "react",
    "react.js": "react",
    "react": "react",
    "nodejs": "node",
    "node.js": "node",
    "node": "node",
    "nextjs": "nextjs",
    "next.js": "nextjs",
    "expressjs": "express",
    "express.js": "express",
    "vuejs": "vue",
    "vue.js": "vue",
    "angularjs": "angular",
    "postgres": "postgresql",
    "postgresql": "postgresql",
    "rest api": "restapi",
    "rest apis": "restapi",
    "restful api": "restapi",
    "restful apis": "restapi",
    "rest api design": "restapi",
    "rest api development": "restapi",
    "restful web services": "restapi",
    "object oriented programming": "oop",
    "object-oriented programming": "oop",
    "oops": "oop",
    "oop": "oop",
    "data structures and algorithms": "dsa",
    "data structures & algorithms": "dsa",
    "data structures": "dsa",
    "dsa": "dsa",
    "database management systems": "dbms",
    "database management system": "dbms",
    "dbms": "dbms",
    "ci/cd": "cicd",
    "ci cd": "cicd",
    "cicd": "cicd",
    "power bi": "powerbi",
    "powerbi": "powerbi",
    "scikit learn": "scikitlearn",
    "scikit-learn": "scikitlearn",
    "sklearn": "scikitlearn",
    "sql queries": "sql",
    "structured query language": "sql",
    "sql": "sql",
}

KNOWN_FRAMEWORK_KEYS: set[str] = {
    "springboot",
    "spring",
    "fastapi",
    "django",
    "flask",
    "react",
    "angular",
    "vue",
    "nextjs",
    "express",
    "node",
    "hibernate",
    "jpa",
    "springdatajpa",
    "tensorflow",
    "pytorch",
    "scikitlearn",
    "pandas",
    "numpy",
    "pyspark",
    "spark",
    "airflow",
    "dbt",
    "tailwindcss",
    "tailwind",
    "redux",
    "junit",
}

STATUS_RANK: dict[str, int] = {
    "Demonstrated": 4,
    "Related or indirect evidence": 3,
    "Mentioned without project evidence": 2,
    "Missing": 1,
}

SQL_INDIRECT_INDICATORS = (
    "mysql",
    "postgresql",
    "postgres",
    "sqlite",
    "jpa",
    "hibernate",
    "spring data",
    "sqlalchemy",
    "typeorm",
    "prisma",
    "orm",
)

SQL_DIRECT_PROFICIENCY_INDICATORS = (
    "sql",
    "join",
    "joins",
    "window function",
    "cte",
    "subquer",
    "stored procedure",
    "query optimization",
    "index",
    "pl/sql",
    "t-sql",
    "aggregate",
    "group by",
)


def normalize_skill_key(skill: str) -> str:
    """Normalize a skill label into a canonical deduplication key."""
    cleaned = " ".join((skill or "").strip().lower().split())
    if cleaned in CANONICAL_SKILL_ALIASES:
        return CANONICAL_SKILL_ALIASES[cleaned]
    compact = re.sub(r"[^a-z0-9+#]+", "", cleaned)
    if compact in CANONICAL_SKILL_ALIASES:
        return CANONICAL_SKILL_ALIASES[compact]
    return compact or cleaned


def _deduplicate_skill_list(items: list[str], seen_global: Optional[set[str]] = None) -> list[str]:
    """Deduplicate a list of skill strings using canonical normalization."""
    local_seen: set[str] = set()
    out: list[str] = []
    for raw in items:
        label = " ".join((raw or "").strip().split())
        if not label:
            continue
        key = normalize_skill_key(label)
        if key in local_seen:
            continue
        if seen_global is not None and key in seen_global:
            continue
        local_seen.add(key)
        if seen_global is not None:
            seen_global.add(key)
        out.append(label)
    return out


def _deduplicate_job_requirements(combined: CombinedAnalysisOutput) -> None:
    """Deduplicate normalized job requirements across categories in-place."""
    jr = combined.job_requirements
    seen_mandatory: set[str] = set()
    jr.frameworks = _deduplicate_skill_list(jr.frameworks, seen_mandatory)
    jr.core_technical_skills = _deduplicate_skill_list(
        jr.core_technical_skills, seen_mandatory
    )
    jr.technical_fundamentals = _deduplicate_skill_list(
        jr.technical_fundamentals, seen_mandatory
    )
    jr.preferred_skills = _deduplicate_skill_list(jr.preferred_skills, seen_mandatory)


def _find_related_project_evidence(
    canon_key: str,
    combined: CombinedAnalysisOutput,
    sanitized_resume: str,
) -> Optional[tuple[str, str, str]]:
    """Detect indirect/related project evidence for common skills when missing."""
    projects = combined.resume_profile.projects
    resume_lower = sanitized_resume.lower()

    related_map: dict[str, tuple[tuple[str, ...], str]] = {
        "sql": (
            SQL_INDIRECT_INDICATORS,
            "Uses relational DB/ORM tooling ({matched}) in project '{proj}'; provides indirect SQL familiarity but does not prove advanced SQL proficiency.",
        ),
        "advancedsql": (
            SQL_INDIRECT_INDICATORS,
            "Uses relational DB/ORM tooling ({matched}) in project '{proj}'; does not prove advanced SQL query optimization or window functions.",
        ),
        "restapi": (
            ("fastapi", "spring boot", "springboot", "express", "django", "flask", "endpoint"),
            "Built web/service routes with {matched} in project '{proj}' (related API implementation).",
        ),
        "nosql": (
            ("mongodb", "dynamodb", "cassandra", "firestore", "redis"),
            "Used {matched} in project '{proj}' (related NoSQL database experience).",
        ),
        "etl": (
            ("airflow", "pyspark", "spark", "dbt", "pandas", "pipeline"),
            "Implemented data processing with {matched} in project '{proj}' (related ETL experience).",
        ),
        "datavisualization": (
            ("tableau", "power bi", "powerbi", "matplotlib", "seaborn", "plotly"),
            "Created charts/visuals using {matched} in project '{proj}'.",
        ),
    }

    if canon_key not in related_map:
        return None
    tokens, template = related_map[canon_key]

    for proj in projects:
        proj_blob = f"{proj.name} {proj.summary} {' '.join(proj.technologies)}".lower()
        matched = next((tok for tok in tokens if tok in proj_blob), None)
        if matched:
            msg = template.format(matched=matched, proj=proj.name)
            return proj.name, msg, msg

    # Fallback: check if mentioned in resume without project
    matched_resume = next((tok for tok in tokens if tok in resume_lower), None)
    if matched_resume and canon_key in ("sql", "advancedsql"):
        return (
            "",
            f"Resume mentions {matched_resume} without direct SQL query examples.",
            f"Indirect database reference ({matched_resume}); practice complex SQL joins, aggregations, and indexing.",
        )
    return None


def audit_skill_gaps(
    combined: CombinedAnalysisOutput,
    sanitized_resume: str,
) -> SkillGapAnalysis:
    """Node 3 deterministic audit: deduplicate requirements and verify 4-level evidence."""
    _deduplicate_job_requirements(combined)
    resume_lower = sanitized_resume.lower()
    projects = [p for p in combined.resume_profile.projects if p.name.strip()]
    has_projects = len(projects) > 0

    merged_by_key: dict[str, SkillAssessmentItem] = {}

    demonstrated: list[str] = []
    related_evidence: list[str] = []
    mentioned_no_evidence: list[str] = []
    missing: list[str] = []
    core_gaps: list[str] = []
    framework_gaps: list[str] = list(combined.framework_depth_notes)
    missing_proof: list[str] = list(combined.missing_project_evidence_notes)

    for item in combined.skill_assessments:
        raw_skill = " ".join(item.skill.strip().split())
        if not raw_skill:
            continue
        canon_key = normalize_skill_key(raw_skill)

        # Normalize known framework categories so frameworks aren't duplicated as core_technical
        category = item.category
        if canon_key in KNOWN_FRAMEWORK_KEYS and category == "core_technical":
            category = "framework"
        req_type = "Preferred" if category == "preferred" else "Mandatory"

        status = item.status
        matched_project = item.matched_project.strip() if item.matched_project else None
        evidence = item.supporting_evidence.strip()
        gap_note = item.gap_note.strip()

        # Deterministic SQL / ORM safeguard:
        # MySQL/PostgreSQL/JPA alone is Related or indirect evidence for SQL unless direct SQL query work is shown.
        if canon_key in ("sql", "advancedsql") and status == "Demonstrated":
            ev_lower = f"{evidence} {resume_lower}".lower()
            has_indirect_only = any(tok in ev_lower for tok in SQL_INDIRECT_INDICATORS)
            # Check project summaries specifically for explicit SQL query/join/tuning work vs ORM/DB-name only
            proj_sql_direct = any(
                any(
                    term in f"{p.summary}".lower()
                    for term in (
                        "sql quer",
                        "joins",
                        "window function",
                        "cte",
                        "stored procedure",
                        "query optimization",
                        "wrote sql",
                        "complex sql",
                    )
                )
                for p in projects
            )
            explicit_sql_in_proj = any(
                re.search(r"\bsql\b", f"{p.summary}".lower())
                for p in projects
            )
            if has_indirect_only and not (proj_sql_direct or explicit_sql_in_proj) or (
                canon_key == "advancedsql" and not proj_sql_direct
            ):
                status = "Related or indirect evidence"
                if not gap_note:
                    gap_note = (
                        "MySQL/PostgreSQL/JPA experience provides related database familiarity, "
                        "but does not automatically prove advanced SQL proficiency (joins, CTEs, query tuning)."
                    )

        # Deterministic safeguard: "Demonstrated" requires at least one extracted project
        # and a matched project reference.
        if status == "Demonstrated":
            if not has_projects or not matched_project:
                skill_token = raw_skill.lower()
                if skill_token in resume_lower or (
                    evidence and evidence != "No evidence found in resume."
                ):
                    status = "Mentioned without project evidence"
                    matched_project = None
                    if not gap_note:
                        gap_note = "Listed on resume without verifiable project implementation."
                else:
                    status = "Missing"
                    matched_project = None
                    evidence = "No evidence found in resume."

        # Check if a "Missing" skill actually has indirect/related project evidence
        if status == "Missing":
            related_hit = _find_related_project_evidence(
                canon_key, combined, sanitized_resume
            )
            if related_hit:
                rel_proj, rel_ev, rel_gap = related_hit
                status = "Related or indirect evidence"
                matched_project = rel_proj or None
                evidence = rel_ev
                gap_note = rel_gap

        if status == "Related or indirect evidence":
            if not has_projects:
                matched_project = None
            if not evidence or evidence == "No evidence found in resume.":
                evidence = "Related or indirect tooling/database usage found in resume."
            if not gap_note:
                gap_note = f"{raw_skill}: related experience found, but direct proficiency is not yet proven."
        elif status == "Mentioned without project evidence":
            matched_project = None
            if not evidence:
                evidence = "Mentioned in resume skills or coursework without project details."
        elif status == "Missing":
            matched_project = None
            evidence = "No evidence found in resume."

        candidate_item = SkillAssessmentItem(
            skill=raw_skill,
            category=category,
            requirement_type=req_type,
            status=status,
            supporting_evidence=evidence,
            matched_project=matched_project,
            gap_note=gap_note,
        )

        if canon_key in merged_by_key:
            existing = merged_by_key[canon_key]
            # Merge duplicate normalized requirements: prefer Mandatory, prefer framework over core, prefer stronger evidence
            better_status = (
                candidate_item.status
                if STATUS_RANK[candidate_item.status] > STATUS_RANK[existing.status]
                else existing.status
            )
            better_ev = (
                candidate_item.supporting_evidence
                if STATUS_RANK[candidate_item.status] > STATUS_RANK[existing.status]
                else existing.supporting_evidence
            )
            better_proj = candidate_item.matched_project or existing.matched_project
            better_cat = (
                "framework"
                if ("framework" in (existing.category, candidate_item.category))
                else (
                    candidate_item.category
                    if existing.requirement_type == "Preferred"
                    and candidate_item.requirement_type == "Mandatory"
                    else existing.category
                )
            )
            merged_by_key[canon_key] = SkillAssessmentItem(
                skill=existing.skill,
                category=better_cat,
                requirement_type="Preferred" if better_cat == "preferred" else "Mandatory",
                status=better_status,
                supporting_evidence=better_ev,
                matched_project=better_proj if better_status in ("Demonstrated", "Related or indirect evidence") else None,
                gap_note=existing.gap_note or candidate_item.gap_note,
            )
        else:
            merged_by_key[canon_key] = candidate_item

    verified_items = list(merged_by_key.values())

    for cleaned_item in verified_items:
        if cleaned_item.status == "Demonstrated":
            demonstrated.append(cleaned_item.skill)
        elif cleaned_item.status == "Related or indirect evidence":
            related_evidence.append(cleaned_item.skill)
            note = cleaned_item.gap_note or (
                f"{cleaned_item.skill}: indirect/related evidence found; add direct project proof."
            )
            if cleaned_item.requirement_type == "Mandatory":
                missing_proof.append(note)
            if cleaned_item.category == "framework":
                framework_gaps.append(note)
            elif cleaned_item.category in ("core_technical", "fundamental"):
                core_gaps.append(note)
        elif cleaned_item.status == "Mentioned without project evidence":
            mentioned_no_evidence.append(cleaned_item.skill)
            if cleaned_item.requirement_type == "Mandatory":
                missing_proof.append(
                    f"{cleaned_item.skill}: mentioned in resume, but lacks concrete project proof."
                )
            if cleaned_item.category == "framework":
                framework_gaps.append(
                    f"{cleaned_item.skill}: needs hands-on project implementation to prove framework depth."
                )
            elif cleaned_item.category in ("core_technical", "fundamental"):
                core_gaps.append(
                    f"{cleaned_item.skill}: needs project application beyond listing."
                )
        else:
            missing.append(cleaned_item.skill)
            if cleaned_item.category in ("core_technical", "fundamental"):
                core_gaps.append(f"{cleaned_item.skill}: missing from resume.")
            elif cleaned_item.category == "framework":
                framework_gaps.append(f"{cleaned_item.skill}: missing required framework.")

    def _dedup(items: list[str]) -> list[str]:
        out: list[str] = []
        seen_text: set[str] = set()
        for entry in items:
            norm = entry.strip().lower()
            if norm and norm not in seen_text:
                seen_text.add(norm)
                out.append(entry.strip())
        return out

    return SkillGapAnalysis(
        skill_assessments=verified_items,
        demonstrated_skills=_dedup(demonstrated),
        related_evidence_skills=_dedup(related_evidence),
        mentioned_without_evidence_skills=_dedup(mentioned_no_evidence),
        missing_skills=_dedup(missing),
        core_competency_gaps=_dedup(core_gaps),
        framework_depth_gaps=_dedup(framework_gaps),
        missing_project_proof=_dedup(missing_proof),
    )


def enforce_roadmap_priority(
    preparation: PreparationPlanOutput,
    skill_gap: SkillGapAnalysis,
) -> PreparationPlanOutput:
    """Deterministically ensure mandatory skill gaps precede optional-only roadmap days."""
    mandatory_gaps = [
        a.skill.lower()
        for a in skill_gap.skill_assessments
        if a.requirement_type == "Mandatory" and a.status != "Demonstrated"
    ]
    optional_gaps = [
        a.skill.lower()
        for a in skill_gap.skill_assessments
        if a.requirement_type == "Preferred" and a.status != "Demonstrated"
    ]
    if not mandatory_gaps or not optional_gaps:
        return preparation

    def _priority_tier(day_item) -> int:
        blob = (
            f"{day_item.topic} {day_item.learning_objective} "
            f"{day_item.practical_exercise}"
        ).lower()
        hits_mandatory = any(skill in blob for skill in mandatory_gaps)
        hits_optional = any(skill in blob for skill in optional_gaps)
        if hits_mandatory:
            return 0  # Mandatory gaps first
        if hits_optional:
            return 2  # Optional-only days last
        return 1  # General synthesis / interview prep in middle

    reordered = sorted(
        preparation.seven_day_plan,
        key=lambda d: (_priority_tier(d), d.day),
    )
    renumbered = [
        d.model_copy(update={"day": idx + 1}) for idx, d in enumerate(reordered)
    ]
    return PreparationPlanOutput(
        seven_day_plan=renumbered,
        interview_questions=preparation.interview_questions,
    )


def render_markdown_report(
    role_title: str,
    generated_at: str,
    warnings: list[str],
    skill_gap: SkillGapAnalysis,
    score: ReadinessScore,
    preparation: PreparationPlanOutput,
    resources: list[ResourceLink],
) -> str:
    """Format the complete placement readiness report as downloadable Markdown."""
    lines: list[str] = [
        f"# PlaceReady AI — Placement Readiness Report",
        f"**Target Role:** {role_title}  ",
        f"**Generated:** {generated_at}  ",
        f"**Readiness Alignment Score:** **{score.total_score:.1f} / 100** ({score.readiness_band})",
        "",
        f"> **Note:** {score.disclaimer}",
        "",
    ]

    if warnings:
        lines.append("## Security & Validation Notices")
        for w in warnings:
            lines.append(f"- {w}")
        lines.append("")

    lines.extend(
        [
            "## Deterministic Score Breakdown",
            f"_{score.normalization_note}_",
            "",
            "| Category | Applicable | Earned | Max Marks | Mastery | Details |",
            "|---|---|---:|---:|---:|---|",
        ]
    )
    for cat in score.categories:
        app_str = "Yes" if cat.applicable else "N/A"
        lines.append(
            f"| {cat.category_name} | {app_str} | {cat.earned_marks:.1f} | "
            f"{cat.normalized_max_marks:.1f} | {cat.percentage:.1f}% | {cat.explanation} |"
        )

    lines.extend(
        [
            "",
            "## Detailed Skill Comparison",
            "| Skill | Category | Requirement | Status | Supporting Evidence |",
            "|---|---|---|---|---|",
        ]
    )
    for item in skill_gap.skill_assessments:
        ev = item.supporting_evidence.replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {item.skill} | {item.category} | {item.requirement_type} | "
            f"**{item.status}** | {ev} |"
        )

    lines.extend(["", "## Core Competency, Framework Depth & Project Gaps"])
    if skill_gap.core_competency_gaps:
        lines.append("### Core Competency Gaps")
        lines.extend(f"- {g}" for g in skill_gap.core_competency_gaps)
    if skill_gap.framework_depth_gaps:
        lines.append("### Framework Depth Gaps")
        lines.extend(f"- {g}" for g in skill_gap.framework_depth_gaps)
    if skill_gap.missing_project_proof:
        lines.append("### Missing Project Evidence")
        lines.extend(f"- {g}" for g in skill_gap.missing_project_proof)

    lines.extend(["", "## 7-Day Personalized Revision Roadmap"])
    for day in preparation.seven_day_plan:
        lines.extend(
            [
                f"### Day {day.day}: {day.topic} ({day.study_duration})",
                f"- **Objective:** {day.learning_objective}",
                f"- **Practical Exercise:** {day.practical_exercise}",
                f"- **Expected Outcome:** {day.expected_outcome}",
                "",
            ]
        )

    lines.extend(["## 5 Tailored Technical Interview Questions"])
    for q in preparation.interview_questions:
        lines.extend(
            [
                f"**Q{q.number}. {q.question}**",
                f"- *Focus Area:* {q.focus_area}",
                f"- *Why Asked:* {q.rationale}",
                f"- *Preparation Tip:* {q.preparation_tip}",
                "",
            ]
        )

    lines.extend(["## Curated Free Learning Search Queries"])
    if resources:
        for res in resources:
            lines.append(
                f"- **{res.skill}** ({res.priority}): "
                f"[Official Docs Search]({res.official_docs_search_url}) | "
                f"[Free Tutorial Search]({res.free_tutorial_search_url}) | "
                f"[Video Course Search]({res.video_tutorial_search_url})"
            )
    else:
        lines.append("- No missing or unverified skills found—focus on mock interviews!")

    return "\n".join(lines)


def _pdf_safe_text(value: str) -> str:
    """Normalize Unicode punctuation and dashes into Latin-1 safe text for built-in PDF fonts."""
    replacements = {
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
        "\u2043": "-",
        "\u00ad": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u2022": "-",
        "\u25cf": "-",
        "\u00b7": "-",
        "\u2026": "...",
        "\u00a0": " ",
        "\u2009": " ",
        "\u202f": " ",
        "\u200b": "",
        "\u200c": "",
        "\u200d": "",
        "\ufeff": "",
        "\u2192": "->",
        "\u2248": "~",
        "\u2265": ">=",
        "\u2264": "<=",
    }
    text = value or ""
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", errors="replace").decode("latin-1")


class _PlaceReadyPDF(FPDF):
    """FPDF subclass providing consistent footer page numbers."""

    def footer(self) -> None:
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 116, 139)
        self.cell(
            0,
            6,
            f"PlaceReady AI - Placement Readiness Report  |  Page {self.page_no()} of {{nb}}",
            align="C",
        )


def render_pdf_report(report: PlacementReadinessReport) -> bytes:
    """Render the complete PlacementReadinessReport as a formatted PDF with full tables."""
    pdf = _PlaceReadyPDF()
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()

    # Header band (Navy + Teal accent rule)
    pdf.set_fill_color(15, 23, 42)
    pdf.rect(0, 0, 210, 34, style="F")
    pdf.set_fill_color(13, 148, 136)
    pdf.rect(0, 34, 210, 1.5, style="F")
    # Reset fill/draw colors so subsequent tables never inherit dark navy fills
    pdf.set_fill_color(255, 255, 255)
    pdf.set_draw_color(203, 213, 225)

    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 15)
    pdf.set_xy(10, 6)
    pdf.cell(190, 7, "PlaceReady AI - Placement Readiness Report", new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(226, 232, 240)
    pdf.set_x(10)
    pdf.multi_cell(
        190,
        4.8,
        _pdf_safe_text(f"Target Role: {report.role_title}"),
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.set_font("Helvetica", "", 8.5)
    pdf.set_text_color(153, 246, 228)
    pdf.set_x(10)
    pdf.cell(190, 4.5, _pdf_safe_text(f"Generated: {report.generated_at}"), new_x="LMARGIN", new_y="NEXT")

    pdf.set_y(41)
    pdf.set_text_color(15, 23, 42)

    def _mc(text: str, h: float = 5.0, wrapmode: str = "WORD") -> None:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(
            pdf.epw,
            h,
            _pdf_safe_text(text),
            new_x="LMARGIN",
            new_y="NEXT",
            wrapmode=wrapmode,
            align="L",
        )

    def _section_title(title: str, min_space: float = 38.0) -> None:
        if pdf.will_page_break(min_space):
            pdf.add_page()
        pdf.ln(3)
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 11.5)
        pdf.set_text_color(30, 58, 138)
        pdf.cell(pdf.epw, 6.5, _pdf_safe_text(title), new_x="LMARGIN", new_y="NEXT")
        pdf.set_draw_color(13, 148, 136)
        pdf.line(pdf.l_margin, pdf.get_y(), 200, pdf.get_y())
        pdf.set_draw_color(203, 213, 225)
        pdf.ln(2.5)
        pdf.set_text_color(15, 23, 42)

    header_style = FontFace(emphasis="BOLD", color=(255, 255, 255), fill_color=(15, 23, 42))

    # Score summary box
    score = report.readiness_score
    box_top = pdf.get_y()
    pdf.set_fill_color(240, 253, 250)
    pdf.set_draw_color(13, 148, 136)
    pdf.rect(pdf.l_margin, box_top, pdf.epw, 20, style="DF")
    pdf.set_fill_color(255, 255, 255)
    pdf.set_draw_color(203, 213, 225)

    pdf.set_xy(pdf.l_margin + 3, box_top + 2.5)
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(
        pdf.epw - 6,
        6,
        _pdf_safe_text(
            f"Readiness Alignment Score: {score.total_score:.1f} / 100  -  {score.readiness_band}"
        ),
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.set_x(pdf.l_margin + 3)
    pdf.set_font("Helvetica", "I", 8.5)
    pdf.set_text_color(51, 65, 85)
    pdf.multi_cell(
        pdf.epw - 6,
        4.2,
        _pdf_safe_text(score.disclaimer),
        new_x="LMARGIN",
        new_y="NEXT",
        align="L",
    )
    pdf.set_y(box_top + 23)
    pdf.set_text_color(15, 23, 42)

    if report.warnings:
        _section_title("Validation & Security Notices", min_space=24.0)
        pdf.set_font("Helvetica", "", 9.0)
        for warning in report.warnings:
            _mc(f"- {warning}", h=4.8)

    # Rubric Breakdown Table (all 7 columns)
    _section_title("Deterministic Score Breakdown", min_space=48.0)
    pdf.set_font("Helvetica", "I", 8.5)
    pdf.set_text_color(71, 85, 105)
    _mc(score.normalization_note, h=4.5)
    pdf.set_text_color(15, 23, 42)
    pdf.ln(1.5)
    pdf.set_font("Helvetica", "", 8.0)
    pdf.set_fill_color(255, 255, 255)
    with pdf.table(
        col_widths=(36, 19, 13, 19, 15, 16, 72),
        headings_style=header_style,
        repeat_headings=1,
        text_align="LEFT",
        cell_fill_color=(248, 250, 252),
        cell_fill_mode="ROWS",
        line_height=4.4,
        padding=1.8,
    ) as table:
        hdr = table.row()
        for col_name in ("Category", "Applicable", "Base", "Max Marks", "Earned", "Mastery", "Details"):
            hdr.cell(col_name)
        for cat in score.categories:
            row = table.row()
            row.cell(_pdf_safe_text(cat.category_name))
            row.cell("Yes" if cat.applicable else "N/A")
            row.cell(f"{cat.base_max_marks:.1f}")
            row.cell(f"{cat.normalized_max_marks:.1f}")
            row.cell(f"{cat.earned_marks:.1f}")
            row.cell(f"{cat.percentage:.1f}%")
            row.cell(_pdf_safe_text(cat.explanation))

    # Skill Comparison Table (all 6 columns)
    _section_title("Detailed Skill Comparison & Evidence", min_space=48.0)
    pdf.set_font("Helvetica", "", 8.0)
    pdf.set_fill_color(255, 255, 255)
    with pdf.table(
        col_widths=(26, 23, 21, 32, 28, 60),
        headings_style=header_style,
        repeat_headings=1,
        text_align="LEFT",
        cell_fill_color=(248, 250, 252),
        cell_fill_mode="ROWS",
        line_height=4.4,
        padding=1.8,
    ) as table:
        hdr = table.row()
        for col_name in ("Skill", "Category", "Requirement", "Status", "Matched Project", "Supporting Evidence"):
            hdr.cell(col_name)
        for item in report.skill_gap_analysis.skill_assessments:
            row = table.row()
            row.cell(_pdf_safe_text(item.skill))
            row.cell(_pdf_safe_text(item.category.replace("_", " ").title()))
            row.cell(_pdf_safe_text(item.requirement_type))
            row.cell(_pdf_safe_text(item.status))
            row.cell(_pdf_safe_text(item.matched_project or "-"))
            row.cell(_pdf_safe_text(item.supporting_evidence))

    # Gaps
    gap = report.skill_gap_analysis
    if gap.core_competency_gaps or gap.framework_depth_gaps or gap.missing_project_proof:
        _section_title("Core, Framework & Project Evidence Gaps", min_space=36.0)
        for label, entries in [
            ("Core Competency Gaps", gap.core_competency_gaps),
            ("Framework Depth Gaps", gap.framework_depth_gaps),
            ("Missing Project Evidence", gap.missing_project_proof),
        ]:
            if entries:
                if pdf.will_page_break(18):
                    pdf.add_page()
                pdf.set_font("Helvetica", "B", 9.5)
                pdf.set_text_color(15, 23, 42)
                _mc(label, h=5.5)
                pdf.set_font("Helvetica", "", 8.8)
                pdf.set_text_color(51, 65, 85)
                for entry in entries:
                    _mc(f"  - {entry}", h=4.4)
                pdf.ln(1)
        pdf.set_text_color(15, 23, 42)

    # 7-Day Plan
    _section_title("7-Day Personalized Revision Roadmap", min_space=38.0)
    for day in report.seven_day_plan:
        if pdf.will_page_break(26):
            pdf.add_page()
        pdf.set_font("Helvetica", "B", 9.5)
        pdf.set_text_color(15, 23, 42)
        _mc(f"Day {day.day}: {day.topic} ({day.study_duration})", h=5.2)
        pdf.set_font("Helvetica", "", 8.8)
        pdf.set_text_color(51, 65, 85)
        _mc(f"  Objective: {day.learning_objective}", h=4.4)
        _mc(f"  Exercise: {day.practical_exercise}", h=4.4)
        _mc(f"  Outcome: {day.expected_outcome}", h=4.4)
        pdf.ln(1.5)
    pdf.set_text_color(15, 23, 42)

    # 5 Interview Questions
    _section_title("5 Tailored Technical Interview Questions", min_space=36.0)
    for q in report.interview_questions:
        if pdf.will_page_break(24):
            pdf.add_page()
        pdf.set_font("Helvetica", "B", 9.5)
        pdf.set_text_color(15, 23, 42)
        _mc(f"Q{q.number}. {q.question}", h=5.0)
        pdf.set_font("Helvetica", "", 8.8)
        pdf.set_text_color(51, 65, 85)
        _mc(f"  Focus: {q.focus_area} | Why Asked: {q.rationale}", h=4.4)
        _mc(f"  Tip: {q.preparation_tip}", h=4.4)
        pdf.ln(1.5)
    pdf.set_text_color(15, 23, 42)

    # Learning Resources
    _section_title("Curated Search Queries (Official Docs & Free Tutorials)", min_space=34.0)
    if report.learning_resources:
        for res in report.learning_resources:
            if pdf.will_page_break(22):
                pdf.add_page()
            pdf.set_font("Helvetica", "B", 9.0)
            pdf.set_text_color(15, 23, 42)
            _mc(f"{res.skill} ({res.priority})", h=5.0)
            pdf.set_font("Helvetica", "", 8.2)
            pdf.set_text_color(13, 148, 136)
            _mc(f"  Docs: {res.official_docs_search_url}", h=4.2, wrapmode="CHAR")
            _mc(f"  Tutorials: {res.free_tutorial_search_url}", h=4.2, wrapmode="CHAR")
            _mc(f"  Videos: {res.video_tutorial_search_url}", h=4.2, wrapmode="CHAR")
            pdf.ln(1)
        pdf.set_text_color(15, 23, 42)
    else:
        pdf.set_font("Helvetica", "", 9.0)
        _mc("No missing skills detected.", h=5.0)

    return bytes(pdf.output())


def build_placeready_graph(
    groq_client: Optional[Groq] = None,
    progress_callback: Optional[Callable[[str, str, str], None]] = None,
    rate_limit_retry_delay: float = 2.5,
):
    """Build and compile the 7-node LangGraph StateGraph for PlaceReady AI."""

    def _notify(node_id: str, status: str) -> None:
        if progress_callback:
            label = dict(WORKFLOW_NODES).get(node_id, node_id)
            progress_callback(node_id, label, status)

    def node_validate_inputs(state: AgentState) -> AgentState:
        _notify("validate_inputs", "running")
        validation = validate_inputs_logic(
            state.get("resume_text", ""),
            state.get("job_description", ""),
        )
        if not validation.is_valid:
            _notify("validate_inputs", "failed")
            return {
                "validation": validation,
                "error": " ".join(validation.errors),
                "error_code": "VALIDATION_ERROR",
            }
        _notify("validate_inputs", "completed")
        return {"validation": validation, "llm_calls_made": 0}

    def route_after_validation(state: AgentState) -> str:
        validation = state.get("validation")
        if validation and validation.is_valid:
            return "analyze_resume_and_jd"
        return END

    def node_analyze_resume_and_jd(state: AgentState) -> AgentState:
        _notify("analyze_resume_and_jd", "running")
        api_key = state.get("api_key") or os.getenv("GROQ_API_KEY", "")
        if not api_key and groq_client is None:
            _notify("analyze_resume_and_jd", "failed")
            return {
                "error": "GROQ_API_KEY is missing. Please configure it in your environment or Streamlit Secrets.",
                "error_code": "MISSING_API_KEY",
            }

        client = groq_client or Groq(api_key=api_key, timeout=45.0, max_retries=1)
        model_name = state.get("model_name") or DEFAULT_MODEL
        validation = state["validation"]

        try:
            combined = call_groq_structured(
                client=client,
                model_name=model_name,
                system_prompt=ANALYSIS_SYSTEM_PROMPT,
                user_prompt=build_analysis_user_prompt(
                    validation.sanitized_resume,
                    validation.sanitized_job_description,
                ),
                schema_model=CombinedAnalysisOutput,
                schema_name="combined_resume_jd_analysis",
                rate_limit_retry_delay=rate_limit_retry_delay,
            )
        except AgentExecutionError as exc:
            _notify("analyze_resume_and_jd", "failed")
            return {"error": exc.user_message, "error_code": exc.error_code}

        _notify("analyze_resume_and_jd", "completed")
        return {
            "combined_analysis": combined,
            "llm_calls_made": state.get("llm_calls_made", 0) + 1,
        }

    def route_after_llm1(state: AgentState) -> str:
        if state.get("error"):
            return END
        return "skill_gap_analysis"

    def node_skill_gap_analysis(state: AgentState) -> AgentState:
        _notify("skill_gap_analysis", "running")
        gap = audit_skill_gaps(
            state["combined_analysis"],
            state["validation"].sanitized_resume,
        )
        _notify("skill_gap_analysis", "completed")
        return {"skill_gap_analysis": gap}

    def node_score_readiness(state: AgentState) -> AgentState:
        _notify("score_readiness", "running")
        combined = state["combined_analysis"]
        score = calculate_readiness_score(
            skill_gap=state["skill_gap_analysis"],
            job_requirements=combined.job_requirements,
            candidate_project_count=len(combined.resume_profile.projects),
        )
        _notify("score_readiness", "completed")
        return {"readiness_score": score}

    def node_personalize_preparation(state: AgentState) -> AgentState:
        _notify("personalize_preparation", "running")
        api_key = state.get("api_key") or os.getenv("GROQ_API_KEY", "")
        client = groq_client or Groq(api_key=api_key, timeout=45.0, max_retries=1)
        model_name = state.get("model_name") or DEFAULT_MODEL

        try:
            prep = call_groq_structured(
                client=client,
                model_name=model_name,
                system_prompt=PREPARATION_SYSTEM_PROMPT,
                user_prompt=build_preparation_user_prompt(
                    resume_profile=state["combined_analysis"].resume_profile,
                    job_requirements=state["combined_analysis"].job_requirements,
                    skill_gap=state["skill_gap_analysis"],
                    readiness_score=state["readiness_score"],
                ),
                schema_model=PreparationPlanOutput,
                schema_name="personalized_preparation_plan",
                rate_limit_retry_delay=rate_limit_retry_delay,
            )
        except AgentExecutionError as exc:
            _notify("personalize_preparation", "failed")
            return {"error": exc.user_message, "error_code": exc.error_code}

        _notify("personalize_preparation", "completed")
        prioritized_prep = enforce_roadmap_priority(prep, state["skill_gap_analysis"])
        return {
            "preparation_plan": prioritized_prep,
            "llm_calls_made": state.get("llm_calls_made", 0) + 1,
        }

    def route_after_llm2(state: AgentState) -> str:
        if state.get("error"):
            return END
        return "generate_resources"

    def node_generate_resources(state: AgentState) -> AgentState:
        _notify("generate_resources", "running")
        links = generate_learning_resources(state["skill_gap_analysis"])
        _notify("generate_resources", "completed")
        return {"learning_resources": links}

    def node_compile_final_report(state: AgentState) -> AgentState:
        _notify("compile_final_report", "running")
        combined = state["combined_analysis"]
        validation = state["validation"]
        gap = state["skill_gap_analysis"]
        score = state["readiness_score"]
        prep = state["preparation_plan"]
        links = state["learning_resources"]
        generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

        md = render_markdown_report(
            role_title=combined.job_requirements.role_title,
            generated_at=generated_at,
            warnings=validation.warnings,
            skill_gap=gap,
            score=score,
            preparation=prep,
            resources=links,
        )

        report = PlacementReadinessReport(
            role_title=combined.job_requirements.role_title,
            generated_at=generated_at,
            warnings=validation.warnings,
            injection_detected=validation.injection_detected,
            resume_profile=combined.resume_profile,
            job_requirements=combined.job_requirements,
            skill_gap_analysis=gap,
            readiness_score=score,
            seven_day_plan=prep.seven_day_plan,
            interview_questions=prep.interview_questions,
            learning_resources=links,
            markdown_report=md,
        )
        _notify("compile_final_report", "completed")
        return {"final_report": report}

    graph = StateGraph(AgentState)
    graph.add_node("validate_inputs", node_validate_inputs)
    graph.add_node("analyze_resume_and_jd", node_analyze_resume_and_jd)
    graph.add_node("skill_gap_analysis", node_skill_gap_analysis)
    graph.add_node("score_readiness", node_score_readiness)
    graph.add_node("personalize_preparation", node_personalize_preparation)
    graph.add_node("generate_resources", node_generate_resources)
    graph.add_node("compile_final_report", node_compile_final_report)

    graph.set_entry_point("validate_inputs")
    graph.add_conditional_edges(
        "validate_inputs",
        route_after_validation,
        {"analyze_resume_and_jd": "analyze_resume_and_jd", END: END},
    )
    graph.add_conditional_edges(
        "analyze_resume_and_jd",
        route_after_llm1,
        {"skill_gap_analysis": "skill_gap_analysis", END: END},
    )
    graph.add_edge("skill_gap_analysis", "score_readiness")
    graph.add_edge("score_readiness", "personalize_preparation")
    graph.add_conditional_edges(
        "personalize_preparation",
        route_after_llm2,
        {"generate_resources": "generate_resources", END: END},
    )
    graph.add_edge("generate_resources", "compile_final_report")
    graph.add_edge("compile_final_report", END)

    return graph.compile()


def run_placement_analysis(
    resume_text: str,
    job_description: str,
    api_key: Optional[str] = None,
    model_name: str = DEFAULT_MODEL,
    groq_client: Optional[Groq] = None,
    progress_callback: Optional[Callable[[str, str, str], None]] = None,
    rate_limit_retry_delay: float = 2.5,
) -> AgentState:
    """Execute the full 7-node PlaceReady AI LangGraph workflow and return final state."""
    compiled = build_placeready_graph(
        groq_client=groq_client,
        progress_callback=progress_callback,
        rate_limit_retry_delay=rate_limit_retry_delay,
    )
    initial_state: AgentState = {
        "resume_text": resume_text,
        "job_description": job_description,
        "api_key": api_key or os.getenv("GROQ_API_KEY", ""),
        "model_name": model_name,
        "llm_calls_made": 0,
    }
    return compiled.invoke(initial_state)
