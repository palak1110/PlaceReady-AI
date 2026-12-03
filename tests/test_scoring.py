"""Deterministic scoring and normalization tests for PlaceReady AI."""

from __future__ import annotations

import pytest

from schemas import (
    ExtractedJobRequirements,
    SkillAssessmentItem,
    SkillGapAnalysis,
)
from scoring import calculate_readiness_score


def _make_item(
    skill: str,
    category: str,
    status: str,
    project: str | None = "CampusConnect",
) -> SkillAssessmentItem:
    return SkillAssessmentItem(
        skill=skill,
        category=category,  # type: ignore[arg-type]
        requirement_type="Preferred" if category == "preferred" else "Mandatory",
        status=status,  # type: ignore[arg-type]
        supporting_evidence=(
            f"Used {skill} in {project}."
            if status == "Demonstrated"
            else (
                f"Listed {skill} in skills section."
                if status == "Mentioned without project evidence"
                else "No evidence found in resume."
            )
        ),
        matched_project=project if status == "Demonstrated" else None,
        gap_note="",
    )


def _sample_jd(include_frameworks: bool = True, include_preferred: bool = True) -> ExtractedJobRequirements:
    return ExtractedJobRequirements(
        role_title="Software Engineer (Graduate)",
        core_technical_skills=["Python", "SQL"],
        frameworks=["FastAPI", "React"] if include_frameworks else [],
        technical_fundamentals=["DSA", "OOP"],
        project_expectations=["At least 2 web projects"],
        preferred_skills=["Redis", "AWS"] if include_preferred else [],
    )


def test_strong_candidate_scores_high() -> None:
    """Strong candidate with project-backed core, framework, fundamental, and preferred skills."""
    assessments = [
        _make_item("Python", "core_technical", "Demonstrated"),
        _make_item("SQL", "core_technical", "Demonstrated"),
        _make_item("FastAPI", "framework", "Demonstrated"),
        _make_item("React", "framework", "Demonstrated"),
        _make_item("DSA", "fundamental", "Demonstrated"),
        _make_item("OOP", "fundamental", "Demonstrated"),
        _make_item("Redis", "preferred", "Demonstrated"),
        _make_item("AWS", "preferred", "Mentioned without project evidence"),
    ]
    gap = SkillGapAnalysis(skill_assessments=assessments)
    score = calculate_readiness_score(gap, _sample_jd(), candidate_project_count=3)

    assert score.total_score >= 95.0
    assert score.normalization_applied is False
    assert sum(c.normalized_max_marks for c in score.categories) == pytest.approx(100.0)
    assert "not a hiring probability" in score.disclaimer.lower()


def test_weak_candidate_scores_low() -> None:
    """Weak candidate missing most required skills and lacking projects."""
    assessments = [
        _make_item("Python", "core_technical", "Mentioned without project evidence"),
        _make_item("SQL", "core_technical", "Missing"),
        _make_item("FastAPI", "framework", "Missing"),
        _make_item("React", "framework", "Missing"),
        _make_item("DSA", "fundamental", "Missing"),
        _make_item("OOP", "fundamental", "Missing"),
        _make_item("Redis", "preferred", "Missing"),
    ]
    gap = SkillGapAnalysis(skill_assessments=assessments)
    score = calculate_readiness_score(gap, _sample_jd(), candidate_project_count=0)

    assert score.total_score == pytest.approx(10.0)
    proj_cat = next(c for c in score.categories if c.category_key == "project_evidence")
    assert proj_cat.earned_marks == 0.0


def test_missing_framework_knowledge_penalty() -> None:
    """Candidate strong in core Python/SQL and fundamentals but missing required frameworks."""
    assessments = [
        _make_item("Python", "core_technical", "Demonstrated"),
        _make_item("SQL", "core_technical", "Demonstrated"),
        _make_item("FastAPI", "framework", "Missing"),
        _make_item("React", "framework", "Missing"),
        _make_item("DSA", "fundamental", "Demonstrated"),
        _make_item("OOP", "fundamental", "Demonstrated"),
        _make_item("Redis", "preferred", "Missing"),
    ]
    gap = SkillGapAnalysis(skill_assessments=assessments)
    score = calculate_readiness_score(gap, _sample_jd(), candidate_project_count=2)

    fw_cat = next(c for c in score.categories if c.category_key == "framework")
    proj_cat = next(c for c in score.categories if c.category_key == "project_evidence")
    assert fw_cat.earned_marks == 0.0
    # 2 of 4 mandatory tech+framework skills demonstrated -> 50% of 25 = 12.5
    assert proj_cat.earned_marks == pytest.approx(12.5)
    assert score.total_score == pytest.approx(62.5)


def test_missing_project_evidence_caps_score() -> None:
    """Candidate lists all skills without project evidence: 50% skill credit, 0% project credit."""
    assessments = [
        _make_item("Python", "core_technical", "Mentioned without project evidence"),
        _make_item("SQL", "core_technical", "Mentioned without project evidence"),
        _make_item("FastAPI", "framework", "Mentioned without project evidence"),
        _make_item("React", "framework", "Mentioned without project evidence"),
        _make_item("DSA", "fundamental", "Mentioned without project evidence"),
        _make_item("OOP", "fundamental", "Mentioned without project evidence"),
        _make_item("Redis", "preferred", "Mentioned without project evidence"),
    ]
    gap = SkillGapAnalysis(skill_assessments=assessments)
    score = calculate_readiness_score(gap, _sample_jd(), candidate_project_count=0)

    proj_cat = next(c for c in score.categories if c.category_key == "project_evidence")
    assert proj_cat.earned_marks == 0.0
    # 50% of (40 + 20 + 10 + 5) = 37.5
    assert score.total_score == pytest.approx(37.5)


def test_normalization_when_categories_do_not_apply() -> None:
    """When frameworks and preferred skills are absent from JD, remaining weights normalize to 100."""
    assessments = [
        _make_item("Python", "core_technical", "Demonstrated"),
        _make_item("SQL", "core_technical", "Demonstrated"),
        _make_item("DSA", "fundamental", "Demonstrated"),
        _make_item("OOP", "fundamental", "Demonstrated"),
    ]
    gap = SkillGapAnalysis(skill_assessments=assessments)
    jd = _sample_jd(include_frameworks=False, include_preferred=False)
    score = calculate_readiness_score(gap, jd, candidate_project_count=2)

    assert score.normalization_applied is True
    assert score.total_score == pytest.approx(100.0)
    fw_cat = next(c for c in score.categories if c.category_key == "framework")
    pref_cat = next(c for c in score.categories if c.category_key == "preferred")
    assert fw_cat.applicable is False
    assert pref_cat.applicable is False
    assert sum(c.normalized_max_marks for c in score.categories) == pytest.approx(100.0)


def test_displayed_score_breakdown_sums_exactly_to_total_score() -> None:
    """Displayed 1-decimal category earned_marks must sum exactly to displayed total_score."""
    assessments = [
        _make_item("Python", "core_technical", "Demonstrated"),
        _make_item("SQL", "core_technical", "Related or indirect evidence"),
        _make_item("Java", "core_technical", "Mentioned without project evidence"),
        _make_item("DSA", "fundamental", "Related or indirect evidence"),
        _make_item("OOP", "fundamental", "Missing"),
    ]
    gap = SkillGapAnalysis(skill_assessments=assessments)
    jd = _sample_jd(include_frameworks=False, include_preferred=False)
    score = calculate_readiness_score(gap, jd, candidate_project_count=1)

    displayed_sum = round(sum(round(c.earned_marks, 1) for c in score.categories), 1)
    assert displayed_sum == score.total_score
    for cat in score.categories:
        assert cat.earned_marks == round(cat.earned_marks, 1)
        assert cat.normalized_max_marks == round(cat.normalized_max_marks, 1)


def test_related_or_indirect_evidence_partial_credit() -> None:
    """Related or indirect evidence earns partial credit below Demonstrated and above Mentioned."""
    direct = calculate_readiness_score(
        SkillGapAnalysis(skill_assessments=[_make_item("SQL", "core_technical", "Demonstrated")]),
        _sample_jd(include_frameworks=False, include_preferred=False),
        candidate_project_count=1,
    )
    related = calculate_readiness_score(
        SkillGapAnalysis(
            skill_assessments=[
                _make_item("SQL", "core_technical", "Related or indirect evidence")
            ]
        ),
        _sample_jd(include_frameworks=False, include_preferred=False),
        candidate_project_count=1,
    )
    mentioned = calculate_readiness_score(
        SkillGapAnalysis(
            skill_assessments=[
                _make_item("SQL", "core_technical", "Mentioned without project evidence")
            ]
        ),
        _sample_jd(include_frameworks=False, include_preferred=False),
        candidate_project_count=1,
    )
    assert direct.total_score > related.total_score > mentioned.total_score
