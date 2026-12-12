"""Check links that readers follow in the public Git checkout."""

from pathlib import Path, PurePosixPath
from posixpath import normpath
from subprocess import check_output, run
from urllib.parse import unquote, urlsplit

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
MARKDOWN = MarkdownIt("commonmark").enable("table")
MANUSCRIPT = PurePosixPath("docs/manuscript")


def broken_authoring_links(root: Path) -> list[str]:
    names = check_output(["git", "ls-files", "-z"], cwd=root, text=True)
    tracked = {PurePosixPath(name) for name in names.split("\0") if name}
    targets = tracked | {parent for path in tracked for parent in path.parents}
    public_pages = {PurePosixPath("README.md"), PurePosixPath("AGENTS.md")}
    public_pages.update(
        path
        for path in tracked
        if path.suffix == ".md"
        and path.is_relative_to("docs")
        and (not path.is_relative_to(MANUSCRIPT) or path == MANUSCRIPT / "README.md")
    )
    failures = []
    for source in sorted(public_pages & tracked):
        for block in MARKDOWN.parse((root / source).read_text(encoding="utf-8")):
            for inline in block.children or []:
                if inline.type == "link_open":
                    address = inline.attrGet("href")
                elif inline.type == "image":
                    address = inline.attrGet("src")
                else:
                    continue
                uri = urlsplit(address)
                if uri.scheme or uri.netloc or not uri.path:
                    continue
                target = PurePosixPath(normpath(source.parent / unquote(uri.path)))
                if target not in targets:
                    failures.append(f"{source}: {address}")
    return failures


def test_public_authoring_links_resolve_in_the_tracked_tree():
    failures = broken_authoring_links(ROOT)
    assert not failures, "\n".join(failures)


def test_authoring_check_rejects_locally_present_untracked_targets(tmp_path):
    files = {
        "README.md": (
            "[Guide](docs/guide.md#heading) and [generated report][report].\n\n"
            "[report]: output/report.json\n"
        ),
        "docs/guide.md": "# Heading\n",
        "docs/manuscript/00_reading_guide.md": "[Staged trace](../traces/example.jsonl)\n",
        "output/report.json": "{}\n",
    }
    for name, content in files.items():
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    run(["git", "init", "-q"], cwd=tmp_path, check=True)
    run(["git", "add", "README.md", "docs"], cwd=tmp_path, check=True)

    assert broken_authoring_links(tmp_path) == ["README.md: output/report.json"]
