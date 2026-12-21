"""Check links that readers follow in the public Git checkout."""

from pathlib import Path, PurePosixPath
from posixpath import normpath
from subprocess import check_output, run
from urllib.parse import unquote, urlsplit

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
MARKDOWN = MarkdownIt("commonmark").enable("table")
MANUSCRIPT = PurePosixPath("docs/manuscript")


def is_chapter(path: PurePosixPath) -> bool:
    if path.parent != MANUSCRIPT:
        return False
    return path.match("[0-9][0-9]_*.md") or path.match("front_*.md")


def markdown_links(text: str):
    """Keep image sources separate from links to download the same file."""
    for block in MARKDOWN.parse(text):
        for inline in block.children or []:
            if inline.type == "link_open":
                yield "href", inline.attrGet("href")
            elif inline.type == "image":
                yield "src", inline.attrGet("src")


def tracked_paths(root: Path) -> set[PurePosixPath]:
    names = check_output(["git", "ls-files", "-z"], cwd=root, text=True)
    return {PurePosixPath(name) for name in names.split("\0") if name}


def broken_authoring_links(root: Path) -> list[str]:
    tracked = tracked_paths(root)
    targets = tracked | {parent for path in tracked for parent in path.parents}
    failures = []
    for source in sorted(tracked):
        if source.suffix != ".md" or source.is_relative_to("models"):
            continue
        # Keep navigation such as the manuscript README in the public check.
        if is_chapter(source) or source == MANUSCRIPT / "preamble.md":
            continue
        for _, address in markdown_links((root / source).read_text(encoding="utf-8")):
            uri = urlsplit(address)
            if uri.scheme or uri.netloc or not uri.path:
                continue
            target = PurePosixPath(normpath(source.parent / unquote(uri.path)))
            if target not in targets:
                failures.append(f"{source}: {address}")
    return failures


def test_public_authoring_links_resolve_in_the_tracked_tree():
    tracked = tracked_paths(ROOT)
    for guide, link in (
        (PurePosixPath("README.md"), "docs/manuscript/README.md"),
        (MANUSCRIPT / "README.md", "00_reading_guide.md"),
        (PurePosixPath(".aii/README.md"), "config.yaml"),
    ):
        assert guide in tracked
        assert ("href", link) in markdown_links((ROOT / guide).read_text(encoding="utf-8"))
    failures = broken_authoring_links(ROOT)
    assert not failures, "\n".join(failures)


def test_authoring_check_rejects_locally_present_untracked_targets(tmp_path):
    files = {
        "README.md": (
            "[Guide](docs/guide.md#heading) and [generated report][report].\n\n"
            "[report]: output/report.json\n"
        ),
        ".aii/README.md": "[Evidence](../output/report.json)\n",
        ".github/GNN.md": "[Evidence](../output/report.json)\n",
        "skills/README.md": "[Evidence](../output/report.json)\n",
        "docs/guide.md": "# Heading\n",
        "docs/manuscript/README.md": "[Report](../../output/report.json)\n",
        "docs/manuscript/00_reading_guide.md": "[Staged trace](../traces/example.jsonl)\n",
        "docs/manuscript/front_beliefs.md": "![Plate](../figures/example.png)\n",
        "output/report.json": "{}\n",
    }
    for name, content in files.items():
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    run(["git", "init", "-q"], cwd=tmp_path, check=True)
    run(["git", "add", "."], cwd=tmp_path, check=True)
    assert broken_authoring_links(tmp_path) == []

    run(["git", "rm", "--cached", "-q", "output/report.json"], cwd=tmp_path, check=True)
    assert (tmp_path / "output/report.json").is_file()
    assert broken_authoring_links(tmp_path) == [
        ".aii/README.md: ../output/report.json",
        ".github/GNN.md: ../output/report.json",
        "README.md: output/report.json",
        "docs/manuscript/README.md: ../../output/report.json",
        "skills/README.md: ../output/report.json",
    ]
    run(["git", "add", "output/report.json"], cwd=tmp_path, check=True)
    assert broken_authoring_links(tmp_path) == []
