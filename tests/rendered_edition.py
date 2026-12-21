"""Run explicitly from local_ci.sh --render on each freshly verified edition."""

import json
import os
import re
from hashlib import sha256
from pathlib import Path
from runpy import run_path
from shutil import copyfile
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit

import pytest
import yaml
from test_documentation_links import MANUSCRIPT, ROOT, is_chapter, markdown_links, tracked_paths

RENDERER = run_path(str(ROOT / "scripts/render_manuscript.py"))
GUIDE = "00_reading_guide.md"
TRACE = "../traces/explore-averse.jsonl"
SUMMARY = "../summaries/perception-figure5.csv"
PLATE = "../figures/abstract-beliefs.png"


def authored_links(text: str, repository: str) -> list[tuple[str, str]]:
    links = []
    for attribute, address in markdown_links(text):
        uri = urlsplit(address)
        if unquote(address) == "{{REPOSITORY_URL}}":
            links.append((attribute, repository))
        elif not uri.scheme and not uri.netloc and uri.path:
            links.append((attribute, address))
    return links


def check_page(path: Path, expected: list[tuple[str, str]]) -> None:
    page = RENDERER["ManuscriptPage"](path)
    # Ignore the web theme and section navigation. Keep the sequence, including
    # the full-size link Template adds immediately before each figure image.
    targets = {address for _, address in expected}
    emitted = [
        item for item in page.destinations if item[1].startswith("../") or item[1] in targets
    ]
    ordered = []
    for attribute, address in expected:
        if attribute == "src":
            ordered.append(("href", address))
        ordered.append((attribute, address))
    assert emitted == ordered, f"{path.name} changed authored links or their order"


def expected_pages(bundle: Path, manifest: dict, settings: dict) -> dict:
    repository = settings["publication"]["repository"]
    # Derive the roster from Git, never from the surviving files in a partial build.
    chapters = {}
    for path in sorted(tracked_paths(ROOT)):
        if not is_chapter(path):
            continue
        source = (ROOT / path).read_bytes()
        digest = sha256(source).hexdigest()
        assert manifest["source_sha256"][str(path)] == digest
        assert manifest["files"][f"manuscript/{path.name}"]["sha256"] == digest
        assert (bundle / "manuscript" / path.name).read_bytes() == source
        chapters[path.name] = authored_links(source.decode(), repository)
    assert ("href", repository) in chapters[GUIDE]
    assert ("href", TRACE) in chapters[GUIDE]
    assert ("href", SUMMARY) in chapters["10_beliefs_and_free_energy.md"]
    assert ("src", PLATE) in chapters["front_beliefs.md"]

    # Match the renderer's reading order. Repeated links in the downloads
    # section must not stand in for links in earlier chapters.
    authored = sum(map(len, chapters.values()))
    chapters["90_downloads.md"] = authored_links(RENDERER["artifact_index"](bundle), repository)
    order = [*settings["paper"]["frontmatter"], *sorted(n for n in chapters if n[0].isdigit())]
    assert sorted(order) == sorted(chapters)
    pages = {f"manuscript__{Path(name).stem}.html": chapters[name] for name in order}
    pages["index.html"] = [item for links in pages.values() for item in links]
    print(f"{manifest['revision']}: checking {authored} authored links in chapters and index")
    return pages


def swap_hrefs(html: bytes, first: str, second: str) -> bytes:
    """Swap only the first matching pair, leaving link text and files intact."""
    before, left, rest = html.partition(f'href="{first}"'.encode())
    between, right, after = rest.partition(f'href="{second}"'.encode())
    assert left and right
    return before + right + between + left + after


def copy_linked_files(bundle: Path, probe: Path, files: dict) -> None:
    # A file on disk that packaging would omit cannot satisfy a browser link.
    web = bundle / "web"
    linked = set(web.glob("*.html"))
    for html in tuple(linked):
        for address in RENDERER["ManuscriptPage"](html).links:
            uri = urlsplit(address)
            if not uri.scheme and not uri.netloc and uri.path:
                linked.add((web / unquote(uri.path)).resolve())

    for source in linked:
        relative = source.relative_to(bundle)
        if relative != Path("artifacts.json"):  # The manifest cannot hash itself.
            assert files[relative.as_posix()]["bytes"] == source.stat().st_size > 0
        (probe / relative).parent.mkdir(parents=True, exist_ok=True)
        copyfile(source, probe / relative)


def test_rendered_edition_links():
    bundle = Path(os.environ["STEP_BY_STEP_EDITION"]).resolve(strict=True)
    manifest = json.loads((bundle / "artifacts.json").read_bytes())
    files = manifest["files"]
    variables = json.loads((bundle / "manuscript-variables.json").read_bytes())
    render = json.loads((bundle / "render.json").read_bytes())
    config = (ROOT / MANUSCRIPT / "config.yaml").read_bytes()
    assert files["manuscript/config.yaml"]["sha256"] == sha256(config).hexdigest()
    settings = yaml.safe_load(config)
    publication = settings["publication"]
    repository = publication["repository"]
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_bytes())
    assert variables["REPOSITORY_URL"] == repository == citation["repository-code"]
    assert "REPOSITORY_URL" in render["manuscript_variable_keys"][GUIDE]
    assert manifest["version"] == settings["paper"]["version"] == citation["version"]
    assert publication["doi"] == citation["doi"]
    assert "render.json" in files
    assert render["revision"] == RENDERER["TEMPLATE_REVISION"]
    assert render["files"] == {
        path: record["sha256"]
        for path, record in files.items()
        if path.startswith(("web/", "pdf/"))
    }
    assert render["manuscript_variables_sha256"] == files["manuscript-variables.json"]["sha256"]
    assert render["opening_images"] == list(RENDERER["OPENING"])
    assert render["opening_images"][1] == Path(PLATE).name
    pages = expected_pages(bundle, manifest, settings)
    for name, links in pages.items():
        check_page(bundle / "web" / name, links)

    labels = set(render["numbered_elements"])
    notices = (RENDERER["license_line"](settings), f"DOI: {publication['doi']}")

    def validate(root):
        RENDERER["validate_web"](root / "web", root, labels, notices)

    validate(bundle)
    with TemporaryDirectory(dir=bundle.parent) as temporary:
        probe = Path(temporary)
        copy_linked_files(bundle, probe, files)
        validate(probe)
        # All the files still exist when a link vanishes or two trials trade places.
        for name, first, second in (
            ("manuscript__00_reading_guide.html", repository, None),
            ("index.html", repository, None),
            ("index.html", TRACE, SUMMARY),
            ("manuscript__30_policy_inference.html", TRACE, "../traces/explore-seeking.jsonl"),
        ):
            page = probe / "web" / name
            original = page.read_bytes()
            if second is None:
                page.write_bytes(original.replace(f'href="{first}"'.encode(), b"", 1))
            else:
                page.write_bytes(swap_hrefs(original, first, second))
            with pytest.raises(AssertionError, match="changed authored links"):
                check_page(page, pages[name])
            page.write_bytes(original)
            check_page(page, pages[name])
            change = "missing repository link" if second is None else "swapped destinations"
            print(f"Rejected {change} in {name} and verified restoration")
        for link in (TRACE, SUMMARY, PLATE):
            target = (probe / "web" / link).resolve()
            target.unlink()
            with pytest.raises(ValueError, match=rf"^Broken HTML link in .*: {re.escape(link)}$"):
                validate(probe)
            copyfile(bundle / target.relative_to(probe), target)
            validate(probe)
            print(f"Rejected missing {link} and verified restoration")
