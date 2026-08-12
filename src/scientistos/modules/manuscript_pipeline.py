from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SectionPlan:
    title: str
    purpose: str
    required_claim_ids: tuple[str, ...] = ()
    required_figure_ids: tuple[str, ...] = ()
    word_budget: int = 800


@dataclass(frozen=True)
class ManuscriptPlan:
    title: str
    target_venue: str | None
    sections: tuple[SectionPlan, ...]
    contribution_claim_ids: tuple[str, ...]
    limitations: tuple[str, ...] = ()


@dataclass(frozen=True)
class ManuscriptPackage:
    markdown: str
    missing_claims: tuple[str, ...]
    missing_figures: tuple[str, ...]
    section_titles: tuple[str, ...]


def default_imrad_plan(
    title: str, contribution_claim_ids: tuple[str, ...], *, target_venue: str | None = None
) -> ManuscriptPlan:
    return ManuscriptPlan(
        title=title,
        target_venue=target_venue,
        contribution_claim_ids=contribution_claim_ids,
        sections=(
            SectionPlan(
                "Abstract",
                "Concise verified problem, method, primary result, limitation",
                contribution_claim_ids,
                word_budget=250,
            ),
            SectionPlan(
                "Introduction",
                "Problem, gap, contribution and scope",
                contribution_claim_ids,
                word_budget=1200,
            ),
            SectionPlan(
                "Related Work", "Position contribution against verified prior art", word_budget=1400
            ),
            SectionPlan("Methods", "Reproducible methods and analysis plan", word_budget=1800),
            SectionPlan(
                "Results",
                "Report verified results without interpretation inflation",
                contribution_claim_ids,
                word_budget=1800,
            ),
            SectionPlan(
                "Discussion",
                "Interpret results, alternatives, limitations and external validity",
                contribution_claim_ids,
                word_budget=1600,
            ),
            SectionPlan(
                "Conclusion",
                "Bounded conclusion at supported evidence level",
                contribution_claim_ids,
                word_budget=500,
            ),
        ),
    )


def assemble_manuscript(
    plan: ManuscriptPlan,
    rendered_sections: dict[str, str],
    available_claim_ids: set[str],
    available_figure_ids: set[str],
) -> ManuscriptPackage:
    missing_claims = sorted(
        {c for s in plan.sections for c in s.required_claim_ids if c not in available_claim_ids}
    )
    missing_figures = sorted(
        {f for s in plan.sections for f in s.required_figure_ids if f not in available_figure_ids}
    )
    lines = [f"# {plan.title}", ""]
    if plan.target_venue:
        lines += [f"Target venue: {plan.target_venue}", ""]
    for section in plan.sections:
        body = rendered_sections.get(section.title)
        lines += [f"## {section.title}", ""]
        if body:
            lines += [body.strip(), ""]
        else:
            lines += ["[MISSING SECTION CONTENT]", ""]
    if plan.limitations:
        lines += ["## Declared Limitations", "", *[f"- {x}" for x in plan.limitations], ""]
    return ManuscriptPackage(
        "\n".join(lines),
        tuple(missing_claims),
        tuple(missing_figures),
        tuple(s.title for s in plan.sections),
    )
