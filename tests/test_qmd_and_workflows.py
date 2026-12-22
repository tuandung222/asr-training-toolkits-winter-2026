"""Validate Quarto config, Mermaid echo:false hygiene, anti-AI-slop guards, and lecture chunks."""

from __future__ import annotations

import os
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pytest
import yaml

_ROOT = Path(__file__).resolve().parents[1]
_PY_BLOCK_RE = re.compile(r"```\{python[^}]*\}\n(.*?)```", re.DOTALL)
_MERMAID_RE = re.compile(r"```\{mermaid\}\n(.*?)```", re.DOTALL)

_BANNED_SLOP = [
    "Điểm thiên tài",
    "điểm thiên tài",
    "vượt bậc",
    "sống còn",
    "Đọc biểu đồ trong 3 giây",
    "Ẩn dụ nhanh để nhớ suốt khóa học",
    "Bức tranh toàn cảnh",
    "bức tranh toàn cảnh",
    "chìa khóa vàng",
    "cách mạng hóa",
    "trong kỷ nguyên",
    "không thể phủ nhận",
    "bí quyết",
    "Bí quyết",
]


def _extract_hrefs(items: list) -> list[str]:
    out: list[str] = []
    for item in items:
        if isinstance(item, str):
            out.append(item)
        elif isinstance(item, dict):
            if isinstance(item.get("href"), str):
                out.append(item["href"])
            if isinstance(item.get("contents"), list):
                out.extend(_extract_hrefs(item["contents"]))
    return out


def test_quarto_config_and_workflows() -> None:
    cfg = yaml.safe_load((_ROOT / "_quarto.yml").read_text(encoding="utf-8"))
    assert cfg["project"]["type"] == "website"
    assert cfg["format"]["html"]["lightbox"] is True
    assert cfg["format"]["html"]["include-after-body"] == "assets/diagram-viewer.html"
    assert (_ROOT / "assets" / "diagram-viewer.html").is_file()

    for rel in _extract_hrefs(cfg["website"]["sidebar"]["contents"]) + _extract_hrefs(
        cfg["website"]["navbar"]["left"]
    ):
        assert (_ROOT / rel).is_file(), f"Missing Quarto target: {rel}"

    wfs = sorted((_ROOT / ".github" / "workflows").glob("*.yml"))
    assert len(wfs) >= 2
    for wf in wfs:
        data = yaml.safe_load(wf.read_text(encoding="utf-8"))
        assert isinstance(data, dict) and "jobs" in data


def test_no_leaks_and_mermaid_and_antislop_hygiene() -> None:
    qmds = (
        [_ROOT / "index.qmd", _ROOT / "syllabus.qmd", _ROOT / "glossary.qmd", _ROOT / "README.X.md"]
        + sorted((_ROOT / "docs").glob("*.qmd"))
        + sorted((_ROOT / "reports").glob("*.qmd"))
    )
    for path in qmds:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        assert "file://" not in text, f"file:// leak in {path.name}"
        assert "/Users/" not in text, f"/Users/ leak in {path.name}"
        assert "\u2014" not in text, f"Em-dash found in {path.name}"
        for phrase in _BANNED_SLOP:
            assert phrase not in text, f"AI-slop phrase '{phrase}' in {path.name}"
        for m in _MERMAID_RE.findall(text):
            assert m.lstrip().startswith("%%| echo: false"), (
                f"Mermaid missing '%%| echo: false' in {path.name}"
            )


def _lecture_qmds() -> list[Path]:
    return sorted((_ROOT / "docs").glob("[0-9][0-9]-*.qmd"))


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive:UserWarning")
@pytest.mark.parametrize("qmd_path", _lecture_qmds(), ids=lambda p: p.name)
def test_lecture_depth_and_python_chunks(
    qmd_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    content = qmd_path.read_text(encoding="utf-8")
    assert len(content.splitlines()) >= 180, f"{qmd_path.name} is too thin"
    assert "```{mermaid}" in content, f"{qmd_path.name} must include a Mermaid diagram"
    assert ".callout-warning" in content, f"{qmd_path.name} must include production pitfalls"
    assert ".callout-tip" in content, f"{qmd_path.name} must include a Cheat Sheet"
    assert "<details>" in content, f"{qmd_path.name} must include collapsible answers"
    assert "Tài liệu tham khảo" in content, f"{qmd_path.name} must include references"

    blocks = _PY_BLOCK_RE.findall(content)
    assert len(blocks) >= 2, f"Expected >= 2 python blocks in {qmd_path.name}"

    monkeypatch.setenv("MPLBACKEND", "Agg")
    prev_cwd = Path.cwd()
    ns: dict = {"__name__": "__main__"}
    try:
        os.chdir(qmd_path.parent)
        for idx, code in enumerate(blocks, start=1):
            exec(compile(code, f"{qmd_path.name}#chunk{idx}", "exec"), ns)
    finally:
        plt.close("all")
        os.chdir(prev_cwd)
