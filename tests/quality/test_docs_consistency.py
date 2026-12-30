"""Documentation consistency: relative links, NOTICE paths, EN/ZH commands, capability tables, privacy, report version.

Pure file parsing: runs in CI without Genesis, Torch or a controller.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from urllib.parse import unquote

import pytest

ROOT = Path(__file__).resolve().parents[2]
LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
HTML_ANCHOR = re.compile(r"<a\s+(?:id|name)=\"([^\"]+)\"")
LINE_ANCHOR = re.compile(r"^L(\d+)(?:-L(\d+))?$")
FENCE = re.compile(r"^\s*(```|~~~)")


def _tracked(pattern: str) -> list[Path]:
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("needs a git checkout to list tracked files")
    names = subprocess.run(
        ["git", "ls-files", pattern], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    return [ROOT / name for name in names]


def _prose_lines(text: str) -> list[str]:
    """Lines outside fenced code blocks (``#`` there is a shell comment, not a heading)."""
    lines, fenced = [], False
    for line in text.splitlines():
        if FENCE.match(line):
            fenced = not fenced
            continue
        if not fenced:
            lines.append(line)
    return lines


def _slug(heading: str) -> str:
    """GitHub heading anchor: rendered text, lower-cased, punctuation dropped, spaces to hyphens."""
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading).strip().lower()
    return re.sub(r"[^\w\- ]", "", text).replace(" ", "-")


def _anchors(path: Path) -> set[str]:
    anchors: set[str] = set()
    seen: Counter[str] = Counter()
    for line in _prose_lines(path.read_text(encoding="utf-8")):
        heading = re.match(r"^#{1,6}\s+(.*?)\s*#*\s*$", line)
        if heading:
            slug = _slug(heading.group(1))
            anchors.add(slug if seen[slug] == 0 else f"{slug}-{seen[slug]}")
            seen[slug] += 1
        anchors.update(HTML_ANCHOR.findall(line))
    return anchors


def _link_problems(doc: Path) -> list[str]:
    problems = []
    for line in _prose_lines(doc.read_text(encoding="utf-8")):
        if doc.name == "CHANGELOG.md" and re.match(r"^## \[\d", line):
            break
        for target in LINK.findall(line):
            if re.match(r"^[a-z][a-z0-9+.-]*:", target):  # http:, https:, mailto:, ...
                continue
            path_part, _, anchor = unquote(target).partition("#")
            dest = (doc.parent / path_part).resolve() if path_part else doc
            where = f"{doc.relative_to(ROOT)} -> {target}"
            if not dest.exists():
                problems.append(f"{where}: missing file")
                continue
            if not anchor or dest.is_dir():
                continue
            lines = LINE_ANCHOR.match(anchor)
            if lines:
                last = int(lines.group(2) or lines.group(1))
                count = len(dest.read_text(encoding="utf-8", errors="replace").splitlines())
                if last > count:
                    problems.append(f"{where}: line {last} > {count}")
            elif dest.suffix == ".md" and anchor not in _anchors(dest):
                problems.append(f"{where}: no heading anchor")
    return problems


def test_relative_links_and_anchors_resolve():
    problems = [problem for doc in _tracked("*.md") for problem in _link_problems(doc)]
    assert not problems, "\n".join(problems)


def test_notice_asset_paths_exist():
    text = (ROOT / "NOTICE").read_text(encoding="utf-8")
    paths = []
    for token in re.findall(r"`(assets/[^`]+)`", text):
        if "<" in token:  # placeholder such as assets/urdf/end_effectors/<name>/README.md
            token = token.split("<", 1)[0]
        brace = re.search(r"\{([^}]+)\}", token)
        options = brace.group(1).split(",") if brace else [""]
        paths += [token[: brace.start()] + opt + token[brace.end() :] if brace else token for opt in options]
    assert paths
    missing = [path for path in paths if not (ROOT / path).exists()]
    assert not missing, missing


def _commands(path: Path) -> list[str]:
    """Shell lines of fenced blocks (comments and blanks dropped), in order."""
    commands, fenced = [], False
    for line in path.read_text(encoding="utf-8").splitlines():
        if FENCE.match(line):
            fenced = not fenced
            continue
        stripped = line.strip()
        if fenced and stripped and not stripped.startswith("#"):
            commands.append(stripped)
    return commands


def _translation_pairs() -> list[tuple[Path, Path]]:
    docs = set(_tracked("*.md"))
    return [
        (doc, doc.with_name(doc.stem + "_zh.md")) for doc in sorted(docs) if doc.with_name(doc.stem + "_zh.md") in docs
    ]


def test_english_and_chinese_guides_show_the_same_commands():
    pairs = _translation_pairs()
    assert len(pairs) >= 7
    mismatched = [str(en.relative_to(ROOT)) for en, zh in pairs if _commands(en) != _commands(zh)]
    assert not mismatched, mismatched


def _markdown_table_at(path: Path, header_prefix: str) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(header_prefix))
    table: list[str] = []
    for line in lines[start:]:
        if not line.startswith("|"):
            break
        table.append(line)
    return table


def _first_col_backtick_keys(table_lines: list[str], *, col_idx: int = 0) -> list[str]:
    keys: list[str] = []
    for line in table_lines[2:]:
        cells = [part.strip() for part in line.strip("|").split("|")]
        m = re.search(r"`([A-Za-z0-9_]+)`", cells[col_idx])
        if m:
            keys.append(m.group(1))
    return keys


def test_examples_readme_capability_tables_match_registry():
    from ufactory.robots import assembly
    from ufactory.robots.capabilities import render_robot_capability_table
    from ufactory.visualization.standalone_gripper import STANDALONE_TOOL_SPECS

    en_doc = ROOT / "examples" / "README.md"
    zh_doc = ROOT / "examples" / "README_zh.md"

    assert _markdown_table_at(en_doc, "| Robot | End effectors |") == render_robot_capability_table("en")
    assert _markdown_table_at(zh_doc, "| 机械臂 | 可用末端 |") == render_robot_capability_table("zh")

    en_accessories = _first_col_backtick_keys(_markdown_table_at(en_doc, "| Accessory key | Name |"))
    zh_accessories = _first_col_backtick_keys(_markdown_table_at(zh_doc, "| 配件 key | 名称 |"))
    assert en_accessories == list(assembly.accessories())
    assert zh_accessories == list(assembly.accessories())

    en_plates = _first_col_backtick_keys(_markdown_table_at(en_doc, "| Mounting plate | Robots |"), col_idx=-1)
    zh_plates = _first_col_backtick_keys(_markdown_table_at(zh_doc, "| 安装底板 | 适配机型 |"), col_idx=-1)
    assert set(en_plates) == set(assembly.mounting_plates())
    assert set(zh_plates) == set(assembly.mounting_plates())

    for doc in (en_doc, zh_doc):
        text = doc.read_text(encoding="utf-8")
        match = re.search(r"`--tool \{([^}]+)\}`", text)
        assert match is not None, f"missing --tool choice list in {doc}"
        assert set(match.group(1).split(",")) == set(STANDALONE_TOOL_SPECS)


_SENSITIVE_DOC_ID = re.compile(
    r"\b(?:AI1500[0-9A-Z]{8,}|(?:XF|XI|XS)1305[0-9A-Z]{6,}|LI1006[0-9A-Z]{6,}|UF[0-9]{4}[0-9A-Z]{6,}|192\.168\.\d+\.\d+)\b"
)


def test_tracked_docs_contain_no_real_serials_or_lab_ips() -> None:
    hits: list[str] = []
    for doc in _tracked("*.md"):
        rel = doc.relative_to(ROOT)
        for lineno, line in enumerate(doc.read_text(encoding="utf-8").splitlines(), start=1):
            match = _SENSITIVE_DOC_ID.search(line)
            if match:
                hits.append(f"{rel}:{lineno}: {match.group(0)}")
    assert not hits, "\n".join(hits)


def test_dynamics_readme_matches_report_version() -> None:
    from ufactory.dynamics.report import REPORT_VERSION

    en = (ROOT / "ufactory/dynamics/README.md").read_text(encoding="utf-8")
    zh = (ROOT / "ufactory/dynamics/README_zh.md").read_text(encoding="utf-8")
    assert f"## Report format v{REPORT_VERSION}" in en
    assert f"## 报告格式 v{REPORT_VERSION}" in zh
    for label, text in (("README.md", en), ("README_zh.md", zh)):
        assert f'`report_version = "{REPORT_VERSION}"`' in text, label
        assert f'`data.version = "{REPORT_VERSION}"`' in text, label
