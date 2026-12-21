"""Run explicitly from local_ci.sh --render on each freshly verified edition."""

import json
import os
import re
from collections import Counter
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


def authored_links(text: str, repository: str) -> Counter:
    links = Counter()
    for attribute, address in markdown_links(text):
        uri = urlsplit(address)
        if unquote(address) == "{{REPOSITORY_URL}}":
            links[attribute, repository] += 1
        elif not uri.scheme and not uri.netloc and uri.path:
            links[attribute, address] += 1
    return links


def check_page(path: Path, expected: Counter) -> None:
    page = RENDERER["ManuscriptPage"](path)
    emitted = Counter(("href", href) for href in page.anchors)
    emitted.update(("src", src) for src in page.sources)
    missing = expected - emitted
    assert not missing, f"{path.name} lost authored links: {missing}"


def check_chapters(bundle: Path, manifest: dict, repository: str) -> None:
    web = bundle / "web"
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

    # Count the generated downloads too. A repeated download must not mask a
    # missing link in the combined text or in the chapter where it was written.
    authored = sum(links.total() for links in chapters.values())
    chapters["90_downloads.md"] = authored_links(RENDERER["artifact_index"](bundle), repository)
    combined = Counter()
    for name, links in chapters.items():
        check_page(web / f"manuscript__{Path(name).stem}.html", links)
        combined.update(links)
    check_page(web / "index.html", combined)
    print(f"{manifest['revision']}: verified {authored} authored links in chapters and index")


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
    check_chapters(bundle, manifest, repository)

    labels = set(render["numbered_elements"])
    notices = (RENDERER["license_line"](settings), f"DOI: {publication['doi']}")

    def validate(root):
        RENDERER["validate_web"](root / "web", root, labels, notices)

    validate(bundle)
    with TemporaryDirectory(dir=bundle.parent) as temporary:
        probe = Path(temporary)
        copy_linked_files(bundle, probe, files)
        validate(probe)
        # Native file checks skip external links. Keep the visible text and
        # remove only the repository href, independently in each HTML page.
        for name in ("manuscript__00_reading_guide.html", "index.html"):
            page = probe / "web" / name
            original = page.read_bytes()
            page.write_bytes(original.replace(f'href="{repository}"'.encode(), b""))
            expected = Counter([("href", repository)])
            with pytest.raises(AssertionError, match="lost authored links"):
                check_page(page, expected)
            page.write_bytes(original)
            check_page(page, expected)
            print(f"Rejected missing repository link in {name} and verified restoration")
        for link in (TRACE, SUMMARY, PLATE):
            target = (probe / "web" / link).resolve()
            target.unlink()
            with pytest.raises(ValueError, match=rf"^Broken HTML link in .*: {re.escape(link)}$"):
                validate(probe)
            copyfile(bundle / target.relative_to(probe), target)
            validate(probe)
            print(f"Rejected missing {link} and verified restoration")
