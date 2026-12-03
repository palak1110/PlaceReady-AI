"""Curated, URL-encoded learning search link generator (pure Python, never fabricates URLs)."""

from __future__ import annotations

from urllib.parse import quote_plus

from schemas import ResourceLink, SkillGapAnalysis


def build_search_urls_for_skill(
    skill: str,
    priority: str = "Missing",
) -> ResourceLink:
    """Create URL-encoded search queries for official docs, free tutorials, and videos.

    Never fabricates direct tutorial URLs; every link points to an encoded search query.
    """
    clean_skill = " ".join(skill.strip().split())
    docs_query = f"{clean_skill} official documentation"
    tutorial_query = f"{clean_skill} free tutorial beginners guide"
    video_query = f"{clean_skill} full course tutorial"

    if priority == "Needs Project Evidence":
        tutorial_query = f"{clean_skill} hands on project tutorial github"
        video_query = f"{clean_skill} project tutorial for beginners"

    return ResourceLink(
        skill=clean_skill,
        priority="Missing" if priority == "Missing" else "Needs Project Evidence",
        official_docs_search_url=f"https://www.google.com/search?q={quote_plus(docs_query)}",
        free_tutorial_search_url=f"https://www.google.com/search?q={quote_plus(tutorial_query)}",
        video_tutorial_search_url=f"https://www.youtube.com/results?search_query={quote_plus(video_query)}",
        recommended_search_query=docs_query,
    )


def generate_learning_resources(skill_gap: SkillGapAnalysis) -> list[ResourceLink]:
    """Generate curated search links for every missing skill (and skills lacking project proof)."""
    resources: list[ResourceLink] = []
    seen: set[str] = set()

    for skill in skill_gap.missing_skills:
        norm = skill.strip().lower()
        if norm and norm not in seen:
            seen.add(norm)
            resources.append(build_search_urls_for_skill(skill, priority="Missing"))

    for skill in (
        skill_gap.related_evidence_skills + skill_gap.mentioned_without_evidence_skills
    ):
        norm = skill.strip().lower()
        if norm and norm not in seen:
            seen.add(norm)
            resources.append(
                build_search_urls_for_skill(skill, priority="Needs Project Evidence")
            )

    return resources
