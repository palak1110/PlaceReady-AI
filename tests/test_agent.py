"""End-to-end LangGraph workflow tests with mocked Groq client & safe failure scenarios."""

from __future__ import annotations

import json
import re
import zlib
from types import SimpleNamespace

import httpx
import pytest
from groq import APIStatusError, BadRequestError, RateLimitError

from agent import render_pdf_report, run_placement_analysis, validate_inputs_logic
from schemas import (
    CombinedAnalysisOutput,
    ExtractedJobRequirements,
    ExtractedProject,
    ExtractedResume,
    InterviewQuestion,
    PreparationPlanOutput,
    RevisionDay,
    SkillAssessmentItem,
)
from tests.test_validation import VALID_JD, VALID_RESUME


def _fake_groq_response(payload: dict) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(payload))
            )
        ]
    )


class _SequenceMockGroqClient:
    """Mock Groq SDK client returning predetermined chat completion payloads."""

    def __init__(self, responses: list[object]) -> None:
        self._responses = list(responses)
        self.calls = 0
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )

    def _create(self, **kwargs):
        self.calls += 1
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _build_valid_llm1_payload(include_projects: bool = True) -> dict:
    projects = (
        [
            ExtractedProject(
                name="SmartCampus API",
                summary="Built RESTful backend endpoints using FastAPI and PostgreSQL.",
                technologies=["Python", "FastAPI", "PostgreSQL"],
            )
        ]
        if include_projects
        else []
    )
    out = CombinedAnalysisOutput(
        resume_profile=ExtractedResume(
            candidate_summary="Final-year CS student with backend project experience.",
            technical_skills=["Python", "SQL", "Git"],
            frameworks=["FastAPI", "React"],
            projects=projects,
            coursework=["DBMS", "OS", "OOP"],
            certifications=[],
            fundamentals=["Data Structures & Algorithms", "OOP"],
        ),
        job_requirements=ExtractedJobRequirements(
            role_title="Software Development Engineer Intern (Backend)",
            core_technical_skills=["Python", "SQL", "Git"],
            frameworks=["FastAPI"],
            technical_fundamentals=["Data Structures & Algorithms"],
            project_expectations=["Backend service with database"],
            preferred_skills=["Docker"],
        ),
        skill_assessments=[
            SkillAssessmentItem(
                skill="Python",
                category="core_technical",
                requirement_type="Mandatory",
                status="Demonstrated" if include_projects else "Mentioned without project evidence",
                supporting_evidence="Used Python in SmartCampus API." if include_projects else "Listed in skills.",
                matched_project="SmartCampus API" if include_projects else None,
                gap_note="",
            ),
            SkillAssessmentItem(
                skill="SQL",
                category="core_technical",
                requirement_type="Mandatory",
                status="Demonstrated" if include_projects else "Mentioned without project evidence",
                supporting_evidence="PostgreSQL schema in SmartCampus API." if include_projects else "Listed in skills.",
                matched_project="SmartCampus API" if include_projects else None,
                gap_note="",
            ),
            SkillAssessmentItem(
                skill="Git",
                category="core_technical",
                requirement_type="Mandatory",
                status="Mentioned without project evidence",
                supporting_evidence="Listed in skills section.",
                matched_project=None,
                gap_note="No collaborative Git workflow described in project bullets.",
            ),
            SkillAssessmentItem(
                skill="FastAPI",
                category="framework",
                requirement_type="Mandatory",
                status="Demonstrated" if include_projects else "Mentioned without project evidence",
                supporting_evidence="SmartCampus API built with FastAPI." if include_projects else "Listed in skills.",
                matched_project="SmartCampus API" if include_projects else None,
                gap_note="",
            ),
            SkillAssessmentItem(
                skill="Data Structures & Algorithms",
                category="fundamental",
                requirement_type="Mandatory",
                status="Mentioned without project evidence",
                supporting_evidence="Listed in coursework and skills.",
                matched_project=None,
                gap_note="",
            ),
            SkillAssessmentItem(
                skill="Docker",
                category="preferred",
                requirement_type="Preferred",
                status="Missing",
                supporting_evidence="No evidence found in resume.",
                matched_project=None,
                gap_note="Containerization not present on resume.",
            ),
        ],
        framework_depth_notes=["FastAPI demonstrated in SmartCampus API; add async/auth depth."],
        missing_project_evidence_notes=["Git lacks explicit branching/PR evidence."],
    )
    return out.model_dump()


def _build_valid_llm2_payload() -> dict:
    days = [
        RevisionDay(
            day=i,
            topic=f"Day {i} Placement Focus",
            learning_objective=f"Master topic {i} for backend engineering.",
            study_duration="2.5 hours",
            practical_exercise=f"Build mini exercise #{i} and push to GitHub.",
            expected_outcome=f"Working code artifact #{i}.",
        )
        for i in range(1, 8)
    ]
    questions = [
        InterviewQuestion(
            number=i,
            question=f"Tailored technical question #{i} about SmartCampus API and gaps?",
            focus_area="Backend & System Design",
            rationale="Tests practical understanding of your FastAPI project.",
            preparation_tip="Walk through architecture, tradeoffs, and edge cases.",
        )
        for i in range(1, 6)
    ]
    return PreparationPlanOutput(
        seven_day_plan=days,
        interview_questions=questions,
    ).model_dump()


def test_full_agent_workflow_uses_two_llm_calls_and_produces_report() -> None:
    """Full 7-node LangGraph run makes exactly 2 LLM calls and compiles a verified report."""
    mock_client = _SequenceMockGroqClient(
        [
            _fake_groq_response(_build_valid_llm1_payload()),
            _fake_groq_response(_build_valid_llm2_payload()),
        ]
    )
    events: list[tuple[str, str]] = []

    state = run_placement_analysis(
        resume_text=VALID_RESUME,
        job_description=VALID_JD,
        api_key="dummy-test-key",
        groq_client=mock_client,  # type: ignore[arg-type]
        progress_callback=lambda nid, _lbl, status: events.append((nid, status)),
    )

    assert state.get("error") is None
    assert state["llm_calls_made"] == 2
    assert mock_client.calls == 2

    report = state["final_report"]
    assert len(report.seven_day_plan) == 7
    assert len(report.interview_questions) == 5
    assert "Docker" in report.skill_gap_analysis.missing_skills
    assert any(r.skill == "Docker" for r in report.learning_resources)
    assert "PlaceReady AI" in report.markdown_report
    assert ("compile_final_report", "completed") in events


def test_node3_downgrades_unproven_demonstrated_claim_when_no_projects() -> None:
    """Even if LLM claims Demonstrated with 0 projects, Node 3 deterministically downgrades it."""
    payload = _build_valid_llm1_payload(include_projects=False)
    # Force an adversarial/hallucinated 'Demonstrated' entry despite 0 projects
    payload["skill_assessments"][0]["status"] = "Demonstrated"
    payload["skill_assessments"][0]["matched_project"] = "Fake Project"

    mock_client = _SequenceMockGroqClient(
        [
            _fake_groq_response(payload),
            _fake_groq_response(_build_valid_llm2_payload()),
        ]
    )

    state = run_placement_analysis(
        resume_text=VALID_RESUME,
        job_description=VALID_JD,
        api_key="dummy-test-key",
        groq_client=mock_client,  # type: ignore[arg-type]
    )

    report = state["final_report"]
    python_item = next(
        a for a in report.skill_gap_analysis.skill_assessments if a.skill == "Python"
    )
    assert python_item.status == "Mentioned without project evidence"
    proj_cat = next(
        c for c in report.readiness_score.categories if c.category_key == "project_evidence"
    )
    assert proj_cat.earned_marks == 0.0


def test_malformed_ai_response_fails_safely_without_fake_score() -> None:
    """Malformed JSON from Groq must fail safely and never produce a fake readiness_score."""
    bad_response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="{not valid json"))]
    )
    mock_client = _SequenceMockGroqClient([bad_response])

    state = run_placement_analysis(
        resume_text=VALID_RESUME,
        job_description=VALID_JD,
        api_key="dummy-test-key",
        groq_client=mock_client,  # type: ignore[arg-type]
    )

    assert state.get("error_code") == "MALFORMED_RESPONSE"
    assert state.get("readiness_score") is None
    assert state.get("final_report") is None


def test_rate_limit_or_api_failure_handled_gracefully() -> None:
    """Persistent Groq RateLimitError (429) must halt gracefully with clear error and no fake score."""
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp = httpx.Response(429, request=req)
    rate_err_1 = RateLimitError(
        message="Rate limit exceeded",
        response=resp,
        body={"error": {"message": "Rate limit exceeded"}},
    )
    rate_err_2 = RateLimitError(
        message="Rate limit exceeded",
        response=resp,
        body={"error": {"message": "Rate limit exceeded"}},
    )
    mock_client = _SequenceMockGroqClient([rate_err_1, rate_err_2])

    state = run_placement_analysis(
        resume_text=VALID_RESUME,
        job_description=VALID_JD,
        api_key="dummy-test-key",
        groq_client=mock_client,  # type: ignore[arg-type]
        rate_limit_retry_delay=0.0,
    )

    assert state.get("error_code") == "RATE_LIMIT"
    assert "rate limit" in state.get("error", "").lower()
    assert state.get("readiness_score") is None
    assert state.get("final_report") is None
    assert mock_client.calls == 2


def test_json_validate_failed_falls_back_to_json_object() -> None:
    """Intermittent 400 json_validate_failed recovers cleanly via json_object fallback."""
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp = httpx.Response(400, request=req)
    schema_400 = BadRequestError(
        message="json_validate_failed: Failed to generate JSON",
        response=resp,
        body={"error": {"code": "json_validate_failed"}},
    )
    mock_client = _SequenceMockGroqClient(
        [
            schema_400,
            _fake_groq_response(_build_valid_llm1_payload()),
            _fake_groq_response(_build_valid_llm2_payload()),
        ]
    )

    state = run_placement_analysis(
        resume_text=VALID_RESUME,
        job_description=VALID_JD,
        api_key="dummy-test-key",
        groq_client=mock_client,  # type: ignore[arg-type]
        rate_limit_retry_delay=0.0,
    )

    assert state.get("error") is None
    assert state.get("final_report") is not None
    assert state["llm_calls_made"] == 2


def test_render_pdf_report_produces_valid_pdf_bytes() -> None:
    """PDF export must return valid %PDF bytes with all table columns and multi-page support."""
    payload1 = _build_valid_llm1_payload()
    payload1["job_requirements"]["role_title"] = "Backend Engineer — Graduate ’27"
    # Add extra skills to force multi-page layout and verify proper page breaks
    for idx in range(1, 10):
        payload1["skill_assessments"].append(
            SkillAssessmentItem(
                skill=f"Distributed Systems Skill {idx}",
                category="core_technical",
                requirement_type="Mandatory",
                status="Missing",
                supporting_evidence="No evidence found in resume.",
                matched_project=None,
                gap_note=f"Gap note {idx}",
            ).model_dump()
        )
    mock_client = _SequenceMockGroqClient(
        [
            _fake_groq_response(payload1),
            _fake_groq_response(_build_valid_llm2_payload()),
        ]
    )
    state = run_placement_analysis(
        resume_text=VALID_RESUME,
        job_description=VALID_JD,
        api_key="dummy-test-key",
        groq_client=mock_client,  # type: ignore[arg-type]
    )
    pdf_bytes = render_pdf_report(state["final_report"])
    assert isinstance(pdf_bytes, bytes)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 2000

    # Decompress PDF content streams to confirm all table columns and page footers are rendered
    stream_texts: list[str] = []
    for match in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", pdf_bytes, re.DOTALL):
        try:
            stream_texts.append(zlib.decompress(match.group(1)).decode("latin-1", errors="ignore"))
        except zlib.error:
            pass
    combined_pdf_text = "\n".join(stream_texts)
    for required_col in (
        "Category",
        "Applicable",
        "Max Marks",
        "Earned",
        "Mastery",
        "Details",
        "Skill",
        "Requirement",
        "Status",
        "Matched Project",
        "Supporting Evidence",
    ):
        assert required_col in combined_pdf_text, f"Missing PDF column: {required_col}"
    assert "Page 2 of" in combined_pdf_text


def test_deduplicate_normalized_job_requirements_across_categories() -> None:
    """Normalized duplicates like Spring Boot / SpringBoot across categories collapse into one."""
    payload1 = _build_valid_llm1_payload()
    payload1["job_requirements"]["core_technical_skills"].append("Spring Boot")
    payload1["job_requirements"]["frameworks"].extend(["SpringBoot", "spring-boot"])
    payload1["skill_assessments"].extend(
        [
            SkillAssessmentItem(
                skill="Spring Boot",
                category="core_technical",
                requirement_type="Mandatory",
                status="Missing",
                supporting_evidence="No evidence found in resume.",
                matched_project=None,
                gap_note="",
            ).model_dump(),
            SkillAssessmentItem(
                skill="SpringBoot",
                category="framework",
                requirement_type="Mandatory",
                status="Demonstrated",
                supporting_evidence="Built API with Spring Boot in SmartCampus API.",
                matched_project="SmartCampus API",
                gap_note="",
            ).model_dump(),
        ]
    )
    mock_client = _SequenceMockGroqClient(
        [
            _fake_groq_response(payload1),
            _fake_groq_response(_build_valid_llm2_payload()),
        ]
    )
    state = run_placement_analysis(
        resume_text=VALID_RESUME,
        job_description=VALID_JD,
        api_key="dummy-test-key",
        groq_client=mock_client,  # type: ignore[arg-type]
    )
    report = state["final_report"]
    spring_items = [
        a
        for a in report.skill_gap_analysis.skill_assessments
        if "spring" in a.skill.lower()
    ]
    assert len(spring_items) == 1
    assert spring_items[0].category == "framework"
    assert spring_items[0].status == "Demonstrated"


def test_mysql_postgresql_jpa_counts_as_related_evidence_for_sql() -> None:
    """MySQL/PostgreSQL/JPA experience counts as Related/indirect evidence for SQL, not advanced SQL."""
    resume_jpa = (
        "Ananya Rao | B.Tech Computer Science | CGPA 8.5 | "
        "Skills: Java, Spring Boot, Hibernate, JPA, MySQL, PostgreSQL, Git. "
        "Project: OrderFlow - Built order management backend with Spring Boot, JPA entities, "
        "and MySQL database persistence."
    )
    jd_sql = (
        "Backend Developer Intern. Mandatory skills: Java, Spring Boot, Advanced SQL, "
        "REST APIs, Git, OOP. Responsibilities: Build backend services and write complex SQL queries."
    )
    payload1 = CombinedAnalysisOutput(
        resume_profile=ExtractedResume(
            candidate_summary="Java backend student.",
            technical_skills=["Java", "MySQL", "PostgreSQL", "Git"],
            frameworks=["Spring Boot", "JPA", "Hibernate"],
            projects=[
                ExtractedProject(
                    name="OrderFlow",
                    summary="Built order management backend with Spring Boot, JPA entities, and MySQL persistence.",
                    technologies=["Java", "Spring Boot", "JPA", "MySQL"],
                )
            ],
            coursework=["DBMS", "OOP"],
            certifications=[],
            fundamentals=["OOP"],
        ),
        job_requirements=ExtractedJobRequirements(
            role_title="Backend Developer",
            core_technical_skills=["Java", "Advanced SQL", "Git"],
            frameworks=["Spring Boot"],
            technical_fundamentals=["OOP"],
            project_expectations=["Backend service"],
            preferred_skills=[],
        ),
        skill_assessments=[
            SkillAssessmentItem(
                skill="Java",
                category="core_technical",
                requirement_type="Mandatory",
                status="Demonstrated",
                supporting_evidence="Used Java in OrderFlow.",
                matched_project="OrderFlow",
                gap_note="",
            ),
            SkillAssessmentItem(
                skill="Advanced SQL",
                category="core_technical",
                requirement_type="Mandatory",
                # Simulate an optimistic LLM claiming Demonstrated from JPA/MySQL alone
                status="Demonstrated",
                supporting_evidence="Used JPA and MySQL in OrderFlow.",
                matched_project="OrderFlow",
                gap_note="",
            ),
            SkillAssessmentItem(
                skill="Spring Boot",
                category="framework",
                requirement_type="Mandatory",
                status="Demonstrated",
                supporting_evidence="Built OrderFlow with Spring Boot.",
                matched_project="OrderFlow",
                gap_note="",
            ),
            SkillAssessmentItem(
                skill="Git",
                category="core_technical",
                requirement_type="Mandatory",
                status="Mentioned without project evidence",
                supporting_evidence="Listed in skills.",
                matched_project=None,
                gap_note="",
            ),
            SkillAssessmentItem(
                skill="OOP",
                category="fundamental",
                requirement_type="Mandatory",
                status="Mentioned without project evidence",
                supporting_evidence="Listed in coursework.",
                matched_project=None,
                gap_note="",
            ),
        ],
        framework_depth_notes=[],
        missing_project_evidence_notes=[],
    ).model_dump()

    mock_client = _SequenceMockGroqClient(
        [
            _fake_groq_response(payload1),
            _fake_groq_response(_build_valid_llm2_payload()),
        ]
    )
    state = run_placement_analysis(
        resume_text=resume_jpa,
        job_description=jd_sql,
        api_key="dummy-test-key",
        groq_client=mock_client,  # type: ignore[arg-type]
    )
    report = state["final_report"]
    sql_item = next(
        a for a in report.skill_gap_analysis.skill_assessments if "sql" in a.skill.lower()
    )
    assert sql_item.status == "Related or indirect evidence"
    assert sql_item.skill in report.skill_gap_analysis.related_evidence_skills
    assert "advanced sql" in sql_item.gap_note.lower()


def test_seven_day_roadmap_prioritizes_mandatory_gaps_before_optional() -> None:
    """Mandatory skill gaps must always appear before optional/preferred-only days."""
    payload1 = _build_valid_llm1_payload()
    # Add mandatory missing skill 'Kubernetes' and optional preferred 'Docker'
    payload1["skill_assessments"].append(
        SkillAssessmentItem(
            skill="Kubernetes",
            category="core_technical",
            requirement_type="Mandatory",
            status="Missing",
            supporting_evidence="No evidence found in resume.",
            matched_project=None,
            gap_note="",
        ).model_dump()
    )
    # Construct LLM2 plan with Optional 'Docker' incorrectly on Day 1 and Mandatory 'Kubernetes' on Day 7
    bad_order_days = [
        RevisionDay(
            day=1,
            topic="Docker Basics (Optional)",
            learning_objective="Learn Docker containers.",
            study_duration="2 hours",
            practical_exercise="Containerize sample app with Docker.",
            expected_outcome="Dockerfile built.",
        ),
        RevisionDay(
            day=2,
            topic="Git Branching Workflow",
            learning_objective="Practice Git pull requests.",
            study_duration="2 hours",
            practical_exercise="Create feature branches in Git.",
            expected_outcome="Clean commit history.",
        ),
        RevisionDay(
            day=3,
            topic="Data Structures & Algorithms Practice",
            learning_objective="Solve graph and tree problems.",
            study_duration="3 hours",
            practical_exercise="Solve 5 medium problems.",
            expected_outcome="Faster problem solving.",
        ),
        RevisionDay(
            day=4,
            topic="Backend API Testing",
            learning_objective="Improve API tests.",
            study_duration="2 hours",
            practical_exercise="Add pytest integration tests.",
            expected_outcome="Full endpoint coverage.",
        ),
        RevisionDay(
            day=5,
            topic="System Design Fundamentals",
            learning_objective="Review caching and scaling.",
            study_duration="2 hours",
            practical_exercise="Draw architecture diagram.",
            expected_outcome="Clear tradeoffs.",
        ),
        RevisionDay(
            day=6,
            topic="Mock Technical Interview",
            learning_objective="Practice project explanations.",
            study_duration="2 hours",
            practical_exercise="Record 30-min walkthrough.",
            expected_outcome="Confident answers.",
        ),
        RevisionDay(
            day=7,
            topic="Kubernetes Deployments",
            learning_objective="Learn Kubernetes pods and services.",
            study_duration="3 hours",
            practical_exercise="Deploy service on local Kubernetes cluster.",
            expected_outcome="Working Kubernetes manifest.",
        ),
    ]
    prep_payload = PreparationPlanOutput(
        seven_day_plan=bad_order_days,
        interview_questions=[
            InterviewQuestion(
                number=i,
                question=f"Question {i}?",
                focus_area="Backend",
                rationale="Relevant to project.",
                preparation_tip="Use examples.",
            )
            for i in range(1, 6)
        ],
    ).model_dump()

    mock_client = _SequenceMockGroqClient(
        [_fake_groq_response(payload1), _fake_groq_response(prep_payload)]
    )
    state = run_placement_analysis(
        resume_text=VALID_RESUME,
        job_description=VALID_JD,
        api_key="dummy-test-key",
        groq_client=mock_client,  # type: ignore[arg-type]
    )
    plan = state["final_report"].seven_day_plan
    k8s_day = next(d.day for d in plan if "kubernetes" in d.topic.lower())
    docker_day = next(d.day for d in plan if "docker" in d.topic.lower())
    assert k8s_day < docker_day
    assert [d.day for d in plan] == [1, 2, 3, 4, 5, 6, 7]


@pytest.mark.parametrize(
    ("role_title", "resume_text", "jd_text", "core_skill", "fw_skill"),
    [
        (
            "Backend Developer",
            (
                "Rohan Mehta | B.Tech CSE (CGPA 8.3) | Skills: Java, Python, PostgreSQL, Git. "
                "Project: LedgerAPI - Built REST services with Spring Boot and PostgreSQL."
            ),
            (
                "Backend Developer (Entry Level). Mandatory requirements: Java, SQL, Git, REST APIs, "
                "Spring Boot, OOP, Data Structures and Algorithms."
            ),
            "Java",
            "Spring Boot",
        ),
        (
            "Data Analyst",
            (
                "Sneha Kapoor | B.Tech IT (CGPA 8.6) | Skills: Python, SQL, Excel, Tableau, Statistics. "
                "Project: RetailSales Insights - Analyzed 100k rows with SQL queries and built Tableau dashboards."
            ),
            (
                "Data Analyst (Graduate). Required skills: SQL, Excel, Power BI or Tableau, Python, "
                "Statistics, Data Visualization, Analytics."
            ),
            "SQL",
            "Tableau",
        ),
        (
            "Data Engineer",
            (
                "Karthik Nair | B.Tech CSE (CGPA 8.4) | Skills: Python, SQL, PySpark, Airflow, AWS. "
                "Project: StreamETL - Built batch ETL pipelines using PySpark and Airflow into Snowflake."
            ),
            (
                "Data Engineer (Fresher). Mandatory requirements: Python, SQL, ETL pipelines, "
                "Apache Spark, Airflow, Data Warehouse concepts."
            ),
            "Python",
            "Apache Spark",
        ),
        (
            "Frontend Developer",
            (
                "Meera Iyer | B.Tech ECE (CGPA 8.2) | Skills: JavaScript, TypeScript, HTML, CSS, React, Git. "
                "Project: CampusUI - Built responsive SPA with React, TypeScript, and Tailwind CSS."
            ),
            (
                "Frontend Developer (Junior). Mandatory requirements: JavaScript, TypeScript, HTML, CSS, "
                "React, REST API integration, Git. Responsibilities: Build accessible responsive UI components."
            ),
            "TypeScript",
            "React",
        ),
    ],
)
def test_multi_role_validation_and_workflow(
    role_title: str,
    resume_text: str,
    jd_text: str,
    core_skill: str,
    fw_skill: str,
) -> None:
    """Application must accept and evaluate Backend, Data Analyst, Data Engineer, and Frontend roles."""
    validation = validate_inputs_logic(resume_text, jd_text)
    assert validation.is_valid is True, f"Validation failed for {role_title}: {validation.errors}"

    payload1 = CombinedAnalysisOutput(
        resume_profile=ExtractedResume(
            candidate_summary=f"Candidate targeting {role_title}.",
            technical_skills=[core_skill, "Git"],
            frameworks=[fw_skill],
            projects=[
                ExtractedProject(
                    name=f"{role_title} Capstone",
                    summary=f"Built end-to-end project using {core_skill} and {fw_skill}.",
                    technologies=[core_skill, fw_skill],
                )
            ],
            coursework=["DBMS"],
            certifications=[],
            fundamentals=["Problem Solving"],
        ),
        job_requirements=ExtractedJobRequirements(
            role_title=role_title,
            core_technical_skills=[core_skill],
            frameworks=[fw_skill],
            technical_fundamentals=["Problem Solving"],
            project_expectations=["At least 1 domain project"],
            preferred_skills=[],
        ),
        skill_assessments=[
            SkillAssessmentItem(
                skill=core_skill,
                category="core_technical",
                requirement_type="Mandatory",
                status="Demonstrated",
                supporting_evidence=f"Used {core_skill} in {role_title} Capstone.",
                matched_project=f"{role_title} Capstone",
                gap_note="",
            ),
            SkillAssessmentItem(
                skill=fw_skill,
                category="framework",
                requirement_type="Mandatory",
                status="Demonstrated",
                supporting_evidence=f"Used {fw_skill} in {role_title} Capstone.",
                matched_project=f"{role_title} Capstone",
                gap_note="",
            ),
            SkillAssessmentItem(
                skill="Problem Solving",
                category="fundamental",
                requirement_type="Mandatory",
                status="Mentioned without project evidence",
                supporting_evidence="Listed in coursework.",
                matched_project=None,
                gap_note="",
            ),
        ],
        framework_depth_notes=[],
        missing_project_evidence_notes=[],
    ).model_dump()

    mock_client = _SequenceMockGroqClient(
        [_fake_groq_response(payload1), _fake_groq_response(_build_valid_llm2_payload())]
    )
    state = run_placement_analysis(
        resume_text=resume_text,
        job_description=jd_text,
        api_key="dummy-test-key",
        groq_client=mock_client,  # type: ignore[arg-type]
    )
    assert state.get("error") is None
    report = state["final_report"]
    assert report.role_title == role_title
    assert round(sum(c.earned_marks for c in report.readiness_score.categories), 1) == report.readiness_score.total_score


def test_groq_api_status_error_fails_safely() -> None:
    """Groq 503 APIStatusError must halt safely without fabricating a score."""
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp = httpx.Response(503, request=req)
    api_err = APIStatusError(
        message="Service unavailable",
        response=resp,
        body={"error": {"message": "Service unavailable"}},
    )
    mock_client = _SequenceMockGroqClient([api_err])

    state = run_placement_analysis(
        resume_text=VALID_RESUME,
        job_description=VALID_JD,
        api_key="dummy-test-key",
        groq_client=mock_client,  # type: ignore[arg-type]
    )
    assert state.get("error_code") == "API_STATUS_ERROR"
    assert state.get("readiness_score") is None
    assert state.get("final_report") is None


def test_invalid_inputs_short_circuit_with_zero_llm_calls() -> None:
    """Empty resume must stop at Node 1 without making any Groq API calls."""
    mock_client = _SequenceMockGroqClient([])

    state = run_placement_analysis(
        resume_text="",
        job_description=VALID_JD,
        api_key="dummy-test-key",
        groq_client=mock_client,  # type: ignore[arg-type]
    )

    assert state.get("error_code") == "VALIDATION_ERROR"
    assert mock_client.calls == 0
