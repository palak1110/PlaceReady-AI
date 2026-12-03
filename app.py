"""PlaceReady AI — Intelligent Placement Readiness Agent (Minimal Streamlit Frontend)."""

from __future__ import annotations

import html
import os
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from agent import (
    DEFAULT_MODEL,
    WORKFLOW_NODES,
    render_pdf_report,
    run_placement_analysis,
)
from schemas import PlacementReadinessReport

load_dotenv(override=True)

SAMPLES_DIR = Path(__file__).parent / "samples"

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.75rem;
        padding-bottom: 2.5rem;
        max-width: 1180px;
    }
    .app-header {
        border-bottom: 2px solid #0D9488;
        padding-bottom: 0.9rem;
        margin-bottom: 1.4rem;
    }
    .app-title {
        color: #0F172A;
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin: 0 0 0.25rem 0;
    }
    .app-subtitle {
        color: #475569;
        font-size: 0.96rem;
        margin: 0;
    }
    .notice-bar {
        background: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-left: 3px solid #0D9488;
        border-radius: 6px;
        padding: 0.7rem 0.95rem;
        color: #334155;
        font-size: 0.86rem;
        margin: 0.5rem 0 0.9rem 0;
    }
    .disclaimer-note {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 3px solid #1E3A8A;
        border-radius: 6px;
        padding: 0.75rem 0.95rem;
        color: #1E293B;
        font-size: 0.88rem;
        margin: 0.5rem 0 1rem 0;
    }
    .step-cell {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 6px;
        padding: 0.55rem 0.6rem;
        min-height: 68px;
    }
    .step-cell-completed {
        border-color: #0D9488;
        background: #F0FDFA;
    }
    .step-cell-running {
        border-color: #1E3A8A;
        background: #EFF6FF;
    }
    .step-cell-failed {
        border-color: #DC2626;
        background: #FEF2F2;
    }
    .step-meta {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.2rem;
    }
    .step-name {
        font-size: 0.78rem;
        color: #1E293B;
        line-height: 1.3;
    }
    .status-chip {
        padding: 0.18rem 0.55rem;
        border-radius: 4px;
        font-size: 0.76rem;
        font-weight: 600;
        display: inline-block;
        white-space: nowrap;
    }
    .chip-demo { background: #CCFBF1; color: #115E59; }
    .chip-related { background: #DBEAFE; color: #1E40AF; }
    .chip-mentioned { background: #FEF3C7; color: #92400E; }
    .chip-missing { background: #FEE2E2; color: #991B1B; }
    .pr-table-wrap {
        width: 100%;
        overflow-x: auto;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        background: #FFFFFF;
        margin-bottom: 1.25rem;
    }
    .pr-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.88rem;
        color: #0F172A;
    }
    .pr-table th {
        background: #0F172A;
        color: #FFFFFF;
        text-align: left;
        padding: 0.6rem 0.8rem;
        font-weight: 600;
        font-size: 0.82rem;
        white-space: nowrap;
    }
    .pr-table td {
        padding: 0.58rem 0.8rem;
        border-top: 1px solid #E2E8F0;
        vertical-align: top;
    }
    .pr-table tr:nth-child(even) td {
        background: #F8FAFC;
    }
    .section-heading {
        color: #0F172A;
        font-size: 1.15rem;
        font-weight: 600;
        margin: 1.25rem 0 0.55rem 0;
        padding-bottom: 0.3rem;
        border-bottom: 1px solid #E2E8F0;
    }
    .resource-row {
        padding: 0.5rem 0;
        border-bottom: 1px solid #F1F5F9;
        font-size: 0.9rem;
    }
</style>
"""


def _resolve_api_key() -> str:
    """Resolve GROQ_API_KEY from environment variables or Streamlit secrets safely."""
    env_key = os.getenv("GROQ_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        secret_key = str(st.secrets.get("GROQ_API_KEY", "")).strip()
        if secret_key:
            return secret_key
    except Exception:
        pass
    return ""


def _load_sample_texts() -> tuple[str, str]:
    """Read sample resume and job description from the samples directory."""
    resume_path = SAMPLES_DIR / "resume.txt"
    jd_path = SAMPLES_DIR / "job_description.txt"
    resume_txt = resume_path.read_text(encoding="utf-8") if resume_path.exists() else ""
    jd_txt = jd_path.read_text(encoding="utf-8") if jd_path.exists() else ""
    return resume_txt, jd_txt


def _render_score_gauge(score: float) -> go.Figure:
    """Render a minimal Plotly gauge chart for the deterministic 0-100 readiness score."""
    bar_color = "#0D9488" if score >= 60 else ("#D97706" if score >= 40 else "#DC2626")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": " / 100", "font": {"size": 32, "color": "#0F172A"}},
            title={"text": "Alignment Score", "font": {"size": 14, "color": "#334155"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#94A3B8"},
                "bar": {"color": bar_color, "thickness": 0.25},
                "bgcolor": "#FFFFFF",
                "borderwidth": 1,
                "bordercolor": "#E2E8F0",
                "steps": [
                    {"range": [0, 40], "color": "#FEF2F2"},
                    {"range": [40, 60], "color": "#FFFBEB"},
                    {"range": [60, 80], "color": "#F0FDFA"},
                    {"range": [80, 100], "color": "#CCFBF1"},
                ],
                "threshold": {
                    "line": {"color": "#0F172A", "width": 2},
                    "thickness": 0.75,
                    "value": score,
                },
            },
        )
    )
    fig.update_layout(
        height=265,
        margin=dict(l=20, r=20, t=42, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def _render_skill_gap_chart(report: PlacementReadinessReport) -> go.Figure:
    """Render a minimal horizontal bar chart comparing skill gap counts."""
    gap = report.skill_gap_analysis
    labels = ["Demonstrated", "Related / Indirect", "Mentioned Only", "Missing"]
    counts = [
        len(gap.demonstrated_skills),
        len(gap.related_evidence_skills),
        len(gap.mentioned_without_evidence_skills),
        len(gap.missing_skills),
    ]
    colors = ["#0D9488", "#1E3A8A", "#D97706", "#DC2626"]

    fig = go.Figure(
        data=[
            go.Bar(
                x=counts,
                y=labels,
                orientation="h",
                marker_color=colors,
                text=counts,
                textposition="auto",
                width=0.5,
            )
        ]
    )
    fig.update_layout(
        title={"text": "Skill Evidence Distribution", "font": {"size": 14, "color": "#334155"}},
        xaxis_title="Required Skills",
        height=265,
        margin=dict(l=20, r=20, t=42, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#0F172A"),
        xaxis=dict(gridcolor="#F1F5F9", zeroline=False),
        yaxis=dict(autorange="reversed"),
    )
    return fig


def _render_category_chart(report: PlacementReadinessReport) -> go.Figure:
    """Render a grouped bar chart of earned vs normalized max marks."""
    applicable = [c for c in report.readiness_score.categories if c.applicable]
    names = [c.category_name for c in applicable]
    earned = [c.earned_marks for c in applicable]
    max_marks = [c.normalized_max_marks for c in applicable]

    fig = go.Figure(
        data=[
            go.Bar(name="Earned", x=names, y=earned, marker_color="#0D9488"),
            go.Bar(name="Max Marks", x=names, y=max_marks, marker_color="#1E3A8A"),
        ]
    )
    fig.update_layout(
        barmode="group",
        title={"text": "Rubric Category Breakdown", "font": {"size": 14, "color": "#334155"}},
        yaxis_title="Marks",
        height=290,
        margin=dict(l=20, r=20, t=44, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        yaxis=dict(gridcolor="#F1F5F9"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def _render_workflow_status(container: Any, statuses: dict[str, str]) -> None:
    """Render a clean 7-node LangGraph execution progress stepper."""
    status_meta = {
        "pending": ("Queued", "#64748B", ""),
        "running": ("Running", "#1E3A8A", "step-cell-running"),
        "completed": ("Done", "#0D9488", "step-cell-completed"),
        "failed": ("Failed", "#DC2626", "step-cell-failed"),
    }
    with container.container():
        st.caption("Workflow Pipeline")
        cols = st.columns(7)
        for idx, (node_id, label) in enumerate(WORKFLOW_NODES):
            state = statuses.get(node_id, "pending")
            status_text, color_hex, cell_cls = status_meta.get(
                state, ("Queued", "#64748B", "")
            )
            short_name = label.split(": ", 1)[-1]
            with cols[idx]:
                st.markdown(
                    f'<div class="step-cell {cell_cls}">'
                    f'<div class="step-meta" style="color:{color_hex};">0{idx + 1} · {status_text}</div>'
                    f'<div class="step-name">{html.escape(short_name)}</div>'
                    "</div>",
                    unsafe_allow_html=True,
                )


def _render_landing_header() -> None:
    """Render a clean, minimal workspace header."""
    st.markdown(
        """
        <div class="app-header">
            <h1 class="app-title">PlaceReady AI</h1>
            <p class="app-subtitle">
                Placement readiness evaluation for engineering resumes against target software job descriptions.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar(api_key_configured: bool) -> None:
    """Render a concise configuration and rubric sidebar."""
    with st.sidebar:
        st.markdown("**Configuration**")
        if api_key_configured:
            st.caption("Groq API Key: Configured")
        else:
            st.error("Groq API Key: Missing")
            st.caption(
                "Add `GROQ_API_KEY` to `.env` locally or in Streamlit Secrets before analyzing."
            )

        st.caption(f"Model: `{DEFAULT_MODEL}`")
        st.caption("Max LLM Calls / Run: `2`")

        st.divider()
        st.markdown("**Scoring Rubric (100 Marks)**")
        st.markdown(
            "- Core Technical Skills: **40**\n"
            "- Project Evidence: **25**\n"
            "- Framework Knowledge: **20**\n"
            "- Technical Fundamentals: **10**\n"
            "- Preferred Skills: **5**"
        )
        st.caption(
            "Inapplicable categories are marked N/A and remaining weights normalize to 100."
        )


def _render_rubric_html_table(report: PlacementReadinessReport) -> str:
    """Build an escaped, responsive HTML table for the deterministic rubric breakdown."""
    rows_html: list[str] = []
    for cat in report.readiness_score.categories:
        app_badge = "Yes" if cat.applicable else "N/A"
        rows_html.append(
            "<tr>"
            f"<td><strong>{html.escape(cat.category_name)}</strong></td>"
            f"<td>{app_badge}</td>"
            f"<td>{cat.base_max_marks:.1f}</td>"
            f"<td>{cat.normalized_max_marks:.1f}</td>"
            f"<td><strong>{cat.earned_marks:.1f}</strong></td>"
            f"<td>{cat.percentage:.1f}%</td>"
            f"<td>{html.escape(cat.explanation)}</td>"
            "</tr>"
        )
    return (
        '<div class="pr-table-wrap"><table class="pr-table">'
        "<thead><tr>"
        "<th>Category</th><th>Applicable</th><th>Base</th>"
        "<th>Max Marks</th><th>Earned</th><th>Mastery</th><th>Details</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table></div>"
    )


def _render_skill_html_table(report: PlacementReadinessReport) -> str:
    """Build an escaped, responsive HTML table with status pills for skill comparisons."""
    chip_classes = {
        "Demonstrated": "chip-demo",
        "Related or indirect evidence": "chip-related",
        "Mentioned without project evidence": "chip-mentioned",
        "Missing": "chip-missing",
    }
    rows_html: list[str] = []
    for item in report.skill_gap_analysis.skill_assessments:
        chip_cls = chip_classes.get(item.status, "chip-missing")
        cat_label = item.category.replace("_", " ").title()
        proj = html.escape(item.matched_project) if item.matched_project else "—"
        rows_html.append(
            "<tr>"
            f"<td><strong>{html.escape(item.skill)}</strong></td>"
            f"<td>{html.escape(cat_label)}</td>"
            f"<td>{html.escape(item.requirement_type)}</td>"
            f'<td><span class="status-chip {chip_cls}">{html.escape(item.status)}</span></td>'
            f"<td>{proj}</td>"
            f"<td>{html.escape(item.supporting_evidence)}</td>"
            "</tr>"
        )
    return (
        '<div class="pr-table-wrap"><table class="pr-table">'
        "<thead><tr>"
        "<th>Skill</th><th>Category</th><th>Requirement</th>"
        "<th>Status</th><th>Matched Project</th><th>Supporting Evidence</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table></div>"
    )


def _render_report(report: PlacementReadinessReport) -> None:
    """Render the complete structured placement readiness dashboard."""
    st.divider()
    st.subheader(report.role_title)

    if report.warnings:
        for warning in report.warnings:
            st.warning(warning)

    gap = report.skill_gap_analysis
    score = report.readiness_score
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Readiness Alignment", f"{score.total_score:.1f} / 100")
    m2.metric("Demonstrated", len(gap.demonstrated_skills))
    m3.metric("Related Evidence", len(gap.related_evidence_skills))
    m4.metric("Mentioned Only", len(gap.mentioned_without_evidence_skills))
    m5.metric("Missing", len(gap.missing_skills))

    st.caption(f"{score.readiness_band} — {score.normalization_note}")

    g_col, c_col = st.columns(2)
    with g_col:
        st.plotly_chart(_render_score_gauge(score.total_score), width="stretch")
    with c_col:
        st.plotly_chart(_render_skill_gap_chart(report), width="stretch")

    st.markdown(
        f'<div class="disclaimer-note"><strong>Score Interpretation:</strong> {html.escape(score.disclaimer)}</div>',
        unsafe_allow_html=True,
    )

    # Rubric Breakdown
    st.markdown('<div class="section-heading">Score Breakdown</div>', unsafe_allow_html=True)
    st.plotly_chart(_render_category_chart(report), width="stretch")
    st.markdown(_render_rubric_html_table(report), unsafe_allow_html=True)

    # Detailed Skill Comparison
    st.markdown(
        '<div class="section-heading">Skill Comparison &amp; Resume Evidence</div>',
        unsafe_allow_html=True,
    )
    st.markdown(_render_skill_html_table(report), unsafe_allow_html=True)

    # Framework Depth & Missing Project Evidence
    d_col1, d_col2 = st.columns(2)
    with d_col1:
        st.markdown(
            '<div class="section-heading">Framework &amp; Core Gaps</div>',
            unsafe_allow_html=True,
        )
        if gap.framework_depth_gaps:
            for note in gap.framework_depth_gaps:
                st.markdown(f"- {note}")
        else:
            st.caption("No framework depth gaps identified.")

        if gap.core_competency_gaps:
            st.markdown("**Core Competency Gaps**")
            for note in gap.core_competency_gaps:
                st.markdown(f"- {note}")

    with d_col2:
        st.markdown(
            '<div class="section-heading">Missing Project Evidence</div>',
            unsafe_allow_html=True,
        )
        if gap.missing_project_proof:
            for note in gap.missing_project_proof:
                st.markdown(f"- {note}")
        else:
            st.caption("All claimed mandatory skills are backed by projects.")

    # Seven-Day Roadmap with Interactive Checkboxes
    st.markdown(
        '<div class="section-heading">7-Day Revision Roadmap</div>',
        unsafe_allow_html=True,
    )
    completed_days = 0
    for day in report.seven_day_plan:
        key = f"roadmap_day_{day.day}"
        col_chk, col_body = st.columns([0.05, 0.95])
        with col_chk:
            checked = st.checkbox(
                f"Day {day.day} complete",
                key=key,
                label_visibility="collapsed",
            )
            if checked:
                completed_days += 1
        with col_body:
            prefix = "[Done] " if checked else ""
            with st.expander(
                f"{prefix}Day {day.day}: {day.topic} ({day.study_duration})",
                expanded=(day.day <= 2),
            ):
                st.markdown(f"**Objective:** {day.learning_objective}")
                st.markdown(f"**Practical Exercise:** {day.practical_exercise}")
                st.markdown(f"**Expected Outcome:** {day.expected_outcome}")

    st.progress(
        completed_days / 7.0,
        text=f"Roadmap Progress: {completed_days} of 7 days completed",
    )

    # Five Tailored Interview Questions
    st.markdown(
        '<div class="section-heading">5 Tailored Interview Questions</div>',
        unsafe_allow_html=True,
    )
    for q in report.interview_questions:
        with st.expander(f"Q{q.number}. {q.question}", expanded=(q.number == 1)):
            st.markdown(f"**Focus Area:** `{q.focus_area}`")
            st.markdown(f"**Rationale:** {q.rationale}")
            st.markdown(f"**Preparation Tip:** {q.preparation_tip}")

    # Curated Learning Resource Links
    st.markdown(
        '<div class="section-heading">Learning &amp; Documentation Links</div>',
        unsafe_allow_html=True,
    )
    st.caption("Dynamically URL-encoded search queries (no fabricated tutorial URLs).")
    if report.learning_resources:
        for res in report.learning_resources:
            chip_cls = "chip-missing" if res.priority == "Missing" else "chip-mentioned"
            st.markdown(
                f'<div class="resource-row">'
                f"<strong>{html.escape(res.skill)}</strong> "
                f'<span class="status-chip {chip_cls}">{html.escape(res.priority)}</span> &nbsp;—&nbsp; '
                f'<a href="{html.escape(res.official_docs_search_url)}" target="_blank">Official Docs</a> · '
                f'<a href="{html.escape(res.free_tutorial_search_url)}" target="_blank">Free Tutorials</a> · '
                f'<a href="{html.escape(res.video_tutorial_search_url)}" target="_blank">Video Courses</a>'
                f"</div>",
                unsafe_allow_html=True,
            )
    else:
        st.caption("No missing skills identified.")

    # Export Full Report (PDF + Markdown)
    st.markdown('<div class="section-heading">Export Report</div>', unsafe_allow_html=True)
    pdf_bytes = render_pdf_report(report)
    exp_col1, exp_col2, _ = st.columns([0.24, 0.26, 0.50])
    with exp_col1:
        st.download_button(
            label="Download PDF Report (.pdf)",
            data=pdf_bytes,
            file_name="placeready_readiness_report.pdf",
            mime="application/pdf",
            type="primary",
            width="stretch",
        )
    with exp_col2:
        st.download_button(
            label="Download Markdown (.md)",
            data=report.markdown_report,
            file_name="placeready_readiness_report.md",
            mime="text/markdown",
            width="stretch",
        )


def main() -> None:
    st.set_page_config(
        page_title="PlaceReady AI",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    api_key = _resolve_api_key()
    _render_sidebar(bool(api_key))
    _render_landing_header()

    if "resume_input" not in st.session_state:
        st.session_state["resume_input"] = ""
    if "jd_input" not in st.session_state:
        st.session_state["jd_input"] = ""
    if "latest_report" not in st.session_state:
        st.session_state["latest_report"] = None

    btn_col1, btn_col2, _ = st.columns([0.18, 0.16, 0.66])
    with btn_col1:
        if st.button("Load Sample Data", width="stretch"):
            sample_resume, sample_jd = _load_sample_texts()
            st.session_state["resume_input"] = sample_resume
            st.session_state["jd_input"] = sample_jd
            st.rerun()

    with btn_col2:
        if st.button("Clear Inputs", width="stretch"):
            st.session_state["resume_input"] = ""
            st.session_state["jd_input"] = ""
            st.session_state["latest_report"] = None
            st.rerun()

    col_left, col_right = st.columns(2)
    with col_left:
        resume_text = st.text_area(
            "Student Resume (Plain Text)",
            key="resume_input",
            height=280,
            placeholder=(
                "Paste plain-text resume (education, technical skills, frameworks, "
                "projects with technologies used, coursework, certifications)..."
            ),
        )
    with col_right:
        jd_text = st.text_area(
            "Target Job Description",
            key="jd_input",
            height=280,
            placeholder=(
                "Paste target job description (role title, mandatory skills, frameworks, "
                "CS fundamentals, project expectations, preferred skills)..."
            ),
        )

    st.markdown(
        """
        <div class="notice-bar">
            <strong>Privacy Notice:</strong> Inputs are processed in memory only (not permanently stored),
            treated as untrusted data, and sent over HTTPS to Groq (<code>openai/gpt-oss-120b</code>) for analysis.
        </div>
        """,
        unsafe_allow_html=True,
    )

    analyze_clicked = st.button(
        "Analyze Readiness",
        type="primary",
        width="stretch",
    )

    progress_placeholder = st.empty()

    if analyze_clicked:
        for d in range(1, 8):
            st.session_state.pop(f"roadmap_day_{d}", None)

        node_statuses: dict[str, str] = {nid: "pending" for nid, _ in WORKFLOW_NODES}
        _render_workflow_status(progress_placeholder, node_statuses)

        def on_progress(node_id: str, _label: str, status: str) -> None:
            node_statuses[node_id] = status
            _render_workflow_status(progress_placeholder, node_statuses)

        result_state = run_placement_analysis(
            resume_text=resume_text,
            job_description=jd_text,
            api_key=api_key,
            model_name=DEFAULT_MODEL,
            progress_callback=on_progress,
        )

        if result_state.get("error"):
            st.session_state["latest_report"] = None
            st.error(f"Analysis halted safely: {result_state['error']}")
            st.caption("No readiness score was generated.")
        elif result_state.get("final_report"):
            st.session_state["latest_report"] = result_state["final_report"]

    if st.session_state.get("latest_report") is not None:
        _render_report(st.session_state["latest_report"])


if __name__ == "__main__":
    main()
