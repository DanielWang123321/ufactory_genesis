"""Documentation consistency: relative links, NOTICE asset paths, EN/ZH command parity, ROADMAP exports.

Pure file parsing: runs in CI without Genesis, Torch or a controller.
"""

from __future__ import annotations

import ast
import re
import shlex
import shutil
import subprocess
import tomllib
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
    assert len(pairs) >= 8
    mismatched = [str(en.relative_to(ROOT)) for en, zh in pairs if _commands(en) != _commands(zh)]
    assert not mismatched, mismatched


def test_roadmap_lists_every_root_export():
    tree = ast.parse((ROOT / "ufactory" / "__init__.py").read_text(encoding="utf-8"))
    exported = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "__all__" for t in node.targets)
    )
    line = next(
        line
        for line in (ROOT / "ROADMAP.md").read_text(encoding="utf-8").splitlines()
        if "exports from `ufactory`" in line
    )
    listed = re.findall(r"`([A-Za-z_][A-Za-z0-9_]*)`", line.split(":", 1)[1])
    assert sorted(listed) == sorted(exported)


def test_roadmap_lists_every_console_script():
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["scripts"]
    line = next(
        line
        for line in (ROOT / "ROADMAP.md").read_text(encoding="utf-8").splitlines()
        if line.startswith("- Commands:")
    )
    listed = re.findall(r"`([A-Za-z0-9_-]+)`", line.split(":", 1)[1])
    assert len(listed) == len(set(listed)), f"duplicate commands in ROADMAP.md: {listed}"
    assert sorted(listed) == sorted(scripts)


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


def _extract_rl_script_flags(script_path: Path) -> dict[str, bool]:
    """Return ``{flag: takes_value}`` extracted statically from ``parser.add_argument(...)`` calls."""
    tree = ast.parse(script_path.read_text(encoding="utf-8"))
    flags: dict[str, bool] = {}
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument"
        ):
            continue
        option_strings = [
            arg.value
            for arg in node.args
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("-")
        ]
        if not option_strings:
            continue
        action = next(
            (
                kw.value.value
                for kw in node.keywords
                if kw.arg == "action" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str)
            ),
            None,
        )
        takes_value = action not in {"store_true", "store_false", "count", "version", "help"}
        for flag in option_strings:
            flags[flag] = takes_value
    return flags


def _fenced_shell_commands(doc: Path) -> list[str]:
    commands: list[str] = []
    buf: list[str] = []
    fenced = False
    for line in doc.read_text(encoding="utf-8").splitlines():
        if FENCE.match(line):
            if fenced and buf:
                commands.append(" ".join(buf))
                buf = []
            fenced = not fenced
            continue
        if not fenced:
            continue
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            if buf:
                commands.append(" ".join(buf))
                buf = []
            continue
        if stripped.endswith("\\"):
            buf.append(stripped[:-1].strip())
        else:
            buf.append(stripped)
            commands.append(" ".join(buf))
            buf = []
    return commands


def test_rl_readme_commands_match_entry_flags() -> None:
    rl_docs = sorted(doc for doc in _tracked("*.md") if doc.is_relative_to(ROOT / "examples" / "rl"))
    checked = 0
    for doc in rl_docs:
        rel = doc.relative_to(ROOT)
        for cmd in _fenced_shell_commands(doc):
            tokens = shlex.split(cmd, comments=True)
            if len(tokens) < 3 or tokens[0] not in {"python", "python3"} or tokens[1] != "-m":
                continue
            module = tokens[2]
            if not module.startswith("examples.rl."):
                continue
            script = ROOT / Path(*module.split(".")).with_suffix(".py")
            assert script.is_file(), f"{rel}: unknown RL module {module}"
            flag_specs = _extract_rl_script_flags(script)
            checked += 1
            argv = tokens[3:]
            for idx, tok in enumerate(argv):
                if not tok.startswith("-") or re.fullmatch(r"-\d+(?:\.\d+)?", tok):
                    continue
                flag = tok.split("=", 1)[0]
                assert flag in flag_specs, f"{rel}: {module} has no option {flag!r} in `{cmd}`"
                if "=" not in tok and not flag_specs[flag] and idx + 1 < len(argv):
                    assert argv[idx + 1].startswith("-"), (
                        f"{rel}: boolean flag {flag!r} on {module} takes no value (got {argv[idx + 1]!r})"
                    )
    assert checked >= 20


def test_rl_docs_inline_flags_and_checkpoint_versions() -> None:
    from ufactory.training.pick_place_config import PICK_PLACE_ACTION_CONTRACT, PICK_PLACE_ENV_VERSION
    from ufactory.training.reach_config import REACH_ENV_VERSION

    assert PICK_PLACE_ENV_VERSION == 4
    assert REACH_ENV_VERSION == 3

    for doc_rel in ("examples/README.md", "examples/README_zh.md"):
        text = (ROOT / doc_rel).read_text(encoding="utf-8")
        contract_line = next(line for line in text.splitlines() if "g2_calibrated_v1" in line)
        assert f"v{PICK_PLACE_ENV_VERSION}" in contract_line, doc_rel
        assert PICK_PLACE_ACTION_CONTRACT in contract_line, doc_rel
        assert f"v{REACH_ENV_VERSION}" in contract_line, doc_rel
        assert "v3 checkpoint" not in text and "v3 检查点" not in text, doc_rel

    for doc_rel, forbidden_eval_hint in (
        ("examples/rl/pick_place/README.md", "or pass `-e"),
        ("examples/rl/pick_place/README_zh.md", "或传入 `-e"),
    ):
        text = (ROOT / doc_rel).read_text(encoding="utf-8")
        assert forbidden_eval_hint not in text, doc_rel
        assert "`evaluate.py`" in text and "`--checkpoint`" in text, doc_rel
        assert "config.yaml" in text and "*.vec_normalize.json" in text, doc_rel

    for doc_rel in ("examples/rl/reach/README.md", "examples/rl/reach/README_zh.md"):
        text = (ROOT / doc_rel).read_text(encoding="utf-8")
        assert "config.yaml" in text and "*.vec_normalize.json" in text, doc_rel

    for doc_rel, bad_phrase, dict_word in (
        ("examples/rl/README.md", "pure `torch.Tensor` 5-tuple", "dict"),
        ("examples/rl/README_zh.md", "纯 `torch.Tensor` 5 元组", "字典"),
    ):
        line = next(
            line for line in (ROOT / doc_rel).read_text(encoding="utf-8").splitlines() if "BatchedEnvProtocol" in line
        )
        assert bad_phrase not in line, doc_rel
        assert "extras" in line and dict_word in line, doc_rel


def test_bio_g2_docs_preflight_and_report_parity() -> None:
    for doc_rel in ("examples/README.md", "examples/README_zh.md", "CHANGELOG.md"):
        text = (ROOT / doc_rel).read_text(encoding="utf-8")
        for forbidden in ("Bio G2 `sim` excepted", "Bio G2 sim excepted", "Bio G2 `sim` 除外", "Bio G2 sim 除外"):
            assert forbidden not in text, f"{doc_rel}: unexpected {forbidden!r}"

    en_pp = (ROOT / "examples/simulation/pick_place/README.md").read_text(encoding="utf-8")
    zh_pp = (ROOT / "examples/simulation/pick_place/README_zh.md").read_text(encoding="utf-8")
    assert "when `--sim-report` is omitted" not in en_pp
    assert "未给 `--sim-report` 时用作汇总路径" not in zh_pp

    en_gripper_row = next(line for line in en_pp.splitlines() if line.startswith("| `--gripper`"))
    zh_gripper_row = next(line for line in zh_pp.splitlines() if line.startswith("| `--gripper`"))
    assert "both `sdk-sim` and `real` allow `xarm6` only" in en_gripper_row
    assert "`sdk-sim` 与 `real` 均仅放行 `xarm6`" in zh_gripper_row


def test_tracked_docs_contain_no_real_serials_or_lab_ips() -> None:
    hits: list[str] = []
    for doc in _tracked("*.md"):
        rel = doc.relative_to(ROOT)
        for lineno, line in enumerate(doc.read_text(encoding="utf-8").splitlines(), start=1):
            match = _SENSITIVE_DOC_ID.search(line)
            if match:
                hits.append(f"{rel}:{lineno}: {match.group(0)}")
    assert not hits, "\n".join(hits)
