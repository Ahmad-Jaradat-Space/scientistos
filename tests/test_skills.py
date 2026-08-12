"""The SKILL.md files are loaded by Claude Code and Codex, so a malformed one fails silently.

These check the Agent Skills contract both clients enforce: YAML frontmatter, a name matching
the directory, a non-empty description within the length limit, and no unexpected keys.
"""

from pathlib import Path

import pytest
import yaml

SKILLS_DIR = Path(__file__).resolve().parent.parent / ".claude" / "skills"
ALLOWED_KEYS = {"name", "description", "license", "compatibility", "metadata", "allowed-tools"}
MAX_DESCRIPTION = 1024
MAX_NAME = 64


def skill_dirs():
    return sorted(p for p in SKILLS_DIR.iterdir() if (p / "SKILL.md").is_file())


def frontmatter(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    assert text.startswith("---\n"), f"{path} must start with YAML frontmatter"
    end = text.index("\n---", 4)
    data = yaml.safe_load(text[4:end])
    assert isinstance(data, dict), f"{path} frontmatter must be a mapping"
    return data


def test_skills_directory_is_not_empty():
    assert skill_dirs(), "expected at least one skill"


@pytest.mark.parametrize("skill", skill_dirs(), ids=lambda p: p.name)
def test_skill_frontmatter_is_valid(skill: Path):
    data = frontmatter(skill / "SKILL.md")

    unexpected = set(data) - ALLOWED_KEYS
    assert not unexpected, f"unexpected frontmatter keys: {sorted(unexpected)}"

    name = data.get("name", "")
    assert name == skill.name, "name must match the skill directory name"
    assert 0 < len(name) <= MAX_NAME
    assert name.replace("-", "").isalnum() and name.islower(), (
        "name must be lowercase and hyphenated"
    )
    assert not name.startswith("-") and not name.endswith("-") and "--" not in name

    description = data.get("description", "")
    assert description, "description drives implicit activation and cannot be empty"
    assert len(description) <= MAX_DESCRIPTION


@pytest.mark.parametrize("skill", skill_dirs(), ids=lambda p: p.name)
def test_skill_description_scopes_itself_to_scientistos(skill: Path):
    """A Codex install is global, so a description that does not name its scope misfires."""
    description = frontmatter(skill / "SKILL.md")["description"]
    assert "ScientistOS" in description
    assert (
        "Do not use" in description
        or "Not for" in description
        or "never use" in description.lower()
    )


@pytest.mark.parametrize("skill", skill_dirs(), ids=lambda p: p.name)
def test_skill_body_stays_within_the_progressive_disclosure_budget(skill: Path):
    """Bodies load in full on activation, so keep them well under the ~5k token guidance."""
    body = (skill / "SKILL.md").read_text(encoding="utf-8")
    assert len(body) < 20_000, "move detail into reference files instead"
