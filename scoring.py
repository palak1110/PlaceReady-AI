"""Deterministic placement readiness scoring engine (pure Python, zero LLM calls)."""

from __future__ import annotations

from schemas import (
    CategoryScoreBreakdown,
    ExtractedJobRequirements,
    ReadinessScore,
    SkillAssessmentItem,
    SkillGapAnalysis,
)


BASE_WEIGHTS: dict[str, tuple[str, float]] = {
    "core_technical": ("Core Technical Skills", 40.0),
    "framework": ("Framework Knowledge", 20.0),
    "project_evidence": ("Project Evidence", 25.0),
    "fundamental": ("Technical Fundamentals", 10.0),
    "preferred": ("Preferred Skills", 5.0),
}

STATUS_CREDIT: dict[str, float] = {
    "Demonstrated": 1.0,
    "Related or indirect evidence": 0.6,
    "Mentioned without project evidence": 0.5,
    "Missing": 0.0,
}

PROJECT_EVIDENCE_CREDIT: dict[str, float] = {
    "Demonstrated": 1.0,
    "Related or indirect evidence": 0.5,
    "Mentioned without project evidence": 0.0,
    "Missing": 0.0,
}

SCORE_DISCLAIMER = (
    "This score measures resume-to-job-description alignment based strictly on "
    "verifiable evidence in your text resume. It is NOT a hiring probability or "
    "a measure of your overall engineering potential."
)


def _credit_for_items(items: list[SkillAssessmentItem]) -> float:
    """Compute average credit [0.0, 1.0] across a list of assessed items."""
    if not items:
        return 0.0
    total = sum(STATUS_CREDIT.get(item.status, 0.0) for item in items)
    return total / len(items)


def _format_category_explanation(items: list[SkillAssessmentItem], noun: str) -> str:
    """Build a concise, transparent count summary for a rubric category."""
    demo = sum(1 for i in items if i.status == "Demonstrated")
    related = sum(1 for i in items if i.status == "Related or indirect evidence")
    mentioned = sum(
        1 for i in items if i.status == "Mentioned without project evidence"
    )
    return (
        f"{demo} demonstrated (100% credit), {related} related/indirect (60% credit), "
        f"{mentioned} mentioned without project proof (50% credit) out of "
        f"{len(items)} {noun}."
    )


def _readiness_band(score: float) -> str:
    """Map deterministic 0-100 score to an interpretable placement readiness band."""
    if score >= 80.0:
        return "Strong Alignment (Interview Ready)"
    if score >= 60.0:
        return "Moderate Alignment (Targeted Prep Needed)"
    if score >= 40.0:
        return "Developing Alignment (Build Evidence & Core Gaps)"
    return "Early Stage Alignment (High Skill & Project Gaps)"


def calculate_readiness_score(
    skill_gap: SkillGapAnalysis,
    job_requirements: ExtractedJobRequirements,
    candidate_project_count: int,
) -> ReadinessScore:
    """Calculate a deterministic, normalized 0-100 readiness score from verified gaps.

    Rubric base weights:
      - Core technical skills: 40 marks
      - Framework knowledge: 20 marks
      - Project evidence: 25 marks
      - Technical fundamentals: 10 marks
      - Preferred skills: 5 marks

    All displayed category `earned_marks` and `normalized_max_marks` are rounded
    to 1 decimal place and `total_score` equals the exact sum of category
    `earned_marks` so the breakdown always adds up to the displayed total.
    """
    assessments = skill_gap.skill_assessments

    core_items = [a for a in assessments if a.category == "core_technical"]
    framework_items = [a for a in assessments if a.category == "framework"]
    fundamental_items = [a for a in assessments if a.category == "fundamental"]
    preferred_items = [a for a in assessments if a.category == "preferred"]

    mandatory_tech_items = core_items + framework_items
    project_applicable = bool(
        mandatory_tech_items or job_requirements.project_expectations
    )

    category_specs: list[tuple[str, bool, float, int, str]] = []

    # 1. Core technical skills (40)
    category_specs.append(
        (
            "core_technical",
            len(core_items) > 0,
            _credit_for_items(core_items),
            len(core_items),
            (
                _format_category_explanation(core_items, "core skills")
                if core_items
                else "No core technical skills specified in the job description."
            ),
        )
    )

    # 2. Framework knowledge (20)
    category_specs.append(
        (
            "framework",
            len(framework_items) > 0,
            _credit_for_items(framework_items),
            len(framework_items),
            (
                _format_category_explanation(framework_items, "required frameworks")
                if framework_items
                else "No specific frameworks required in the job description."
            ),
        )
    )

    # 3. Project evidence (25)
    if not project_applicable:
        proj_ratio = 0.0
        proj_count_eval = 0
        proj_desc = "No project or technical demonstration requirements detected."
    elif candidate_project_count <= 0:
        proj_ratio = 0.0
        proj_count_eval = max(len(mandatory_tech_items), 1)
        proj_desc = "0 projects found in resume; project evidence score is 0."
    elif mandatory_tech_items:
        demonstrated_mandatory = sum(
            1 for i in mandatory_tech_items if i.status == "Demonstrated"
        )
        related_mandatory = sum(
            1 for i in mandatory_tech_items if i.status == "Related or indirect evidence"
        )
        weighted_proof = sum(
            PROJECT_EVIDENCE_CREDIT.get(i.status, 0.0) for i in mandatory_tech_items
        )
        proj_ratio = weighted_proof / len(mandatory_tech_items)
        proj_count_eval = len(mandatory_tech_items)
        proj_desc = (
            f"{demonstrated_mandatory} direct and {related_mandatory} indirect/related "
            f"of {len(mandatory_tech_items)} mandatory technical/framework skills backed by "
            f"{candidate_project_count} resume project(s)."
        )
    else:
        proj_ratio = 1.0 if candidate_project_count > 0 else 0.0
        proj_count_eval = len(job_requirements.project_expectations)
        proj_desc = (
            f"{candidate_project_count} project(s) evaluated against "
            f"{proj_count_eval} project expectation(s)."
        )

    category_specs.append(
        (
            "project_evidence",
            project_applicable,
            proj_ratio,
            proj_count_eval,
            proj_desc,
        )
    )

    # 4. Technical fundamentals (10)
    category_specs.append(
        (
            "fundamental",
            len(fundamental_items) > 0,
            _credit_for_items(fundamental_items),
            len(fundamental_items),
            (
                _format_category_explanation(fundamental_items, "fundamental areas")
                if fundamental_items
                else "No CS fundamentals explicitly requested in the job description."
            ),
        )
    )

    # 5. Preferred skills (5)
    category_specs.append(
        (
            "preferred",
            len(preferred_items) > 0,
            _credit_for_items(preferred_items),
            len(preferred_items),
            (
                _format_category_explanation(preferred_items, "preferred skills")
                if preferred_items
                else "No preferred/bonus skills listed in the job description."
            ),
        )
    )

    applicable_base_sum = sum(
        BASE_WEIGHTS[key][1] for key, applicable, _, _, _ in category_specs if applicable
    )

    normalization_applied = 0.0 < applicable_base_sum < 100.0
    scale_factor = (100.0 / applicable_base_sum) if applicable_base_sum > 0 else 1.0

    non_applicable_names: list[str] = []
    raw_norms: list[tuple[str, str, float, bool, float, int, str, float]] = []
    for key, applicable, ratio, items_eval, explanation in category_specs:
        name, base_max = BASE_WEIGHTS[key]
        if applicable:
            norm_max = round(base_max * scale_factor, 1)
        else:
            norm_max = 0.0
            non_applicable_names.append(name)
        raw_norms.append(
            (key, name, base_max, applicable, ratio, items_eval, explanation, norm_max)
        )

    # Ensure normalized max marks across applicable categories sum to exact 100.0 (1 decimal)
    applicable_indices = [idx for idx, item in enumerate(raw_norms) if item[3]]
    if applicable_indices:
        current_sum = round(sum(raw_norms[idx][7] for idx in applicable_indices), 1)
        diff = round(100.0 - current_sum, 1)
        if diff != 0.0:
            largest_idx = max(applicable_indices, key=lambda idx: raw_norms[idx][2])
            entry = raw_norms[largest_idx]
            raw_norms[largest_idx] = (
                entry[0],
                entry[1],
                entry[2],
                entry[3],
                entry[4],
                entry[5],
                entry[6],
                round(entry[7] + diff, 1),
            )

    breakdowns: list[CategoryScoreBreakdown] = []
    for key, name, base_max, applicable, ratio, items_eval, explanation, norm_max in raw_norms:
        if applicable:
            earned = round(norm_max * ratio, 1)
            pct = round((earned / norm_max) * 100.0, 1) if norm_max > 0 else 0.0
        else:
            earned = 0.0
            pct = 0.0

        breakdowns.append(
            CategoryScoreBreakdown(
                category_key=key,
                category_name=name,
                base_max_marks=base_max,
                normalized_max_marks=norm_max,
                earned_marks=earned,
                percentage=pct,
                applicable=applicable,
                items_evaluated=items_eval,
                explanation=explanation,
            )
        )

    # Total score is the exact sum of displayed 1-decimal category earned_marks
    total_score = round(
        min(max(sum(cat.earned_marks for cat in breakdowns), 0.0), 100.0),
        1,
    )
    if normalization_applied:
        normalization_note = (
            "Normalized across applicable categories because the job description did not "
            f"specify: {', '.join(non_applicable_names)}. Applicable weights were scaled "
            f"proportionally from {applicable_base_sum:.0f} to 100 marks."
        )
    else:
        normalization_note = (
            "All 5 rubric categories apply (40 + 20 + 25 + 10 + 5 = 100 marks)."
        )

    return ReadinessScore(
        total_score=total_score,
        readiness_band=_readiness_band(total_score),
        normalization_applied=normalization_applied,
        normalization_note=normalization_note,
        categories=breakdowns,
        disclaimer=SCORE_DISCLAIMER,
    )
