"""Manuscript checks keep sources, formal references, and build values bound."""

import runpy
from pathlib import Path

import pytest

from step_by_step.curriculum import MANUSCRIPT_SOURCE

ROOT = Path(__file__).resolve().parents[1]
RENDERER = runpy.run_path(str(ROOT / "scripts/render_manuscript.py"))


def test_course_and_native_renderer_use_the_canonical_manuscript():
    assert RENDERER["MANUSCRIPT"] == ROOT / MANUSCRIPT_SOURCE == ROOT / "docs/manuscript"
    assert not (ROOT / "manuscript").exists()


def test_one_registry_supplies_prose_formula_and_glossary():
    notation = [{"key": "PREFERENCE", "symbol": "P_C", "meaning": "Normalized preferences"}]

    values = RENDERER["notation_variables"](notation)

    assert values == {
        "SYMBOL_PREFERENCE": "P_C",
        "NOTATION_PREFERENCE": "$P_C$",
        "NOTATION_ROWS": "| $P_C$ | Normalized preferences |",
    }


def test_unresolved_variable_introduced_by_replacement_fails():
    def substitute(text, values):
        return text.replace("{{LABEL}}", values["LABEL"]), []

    with pytest.raises(ValueError, match=r"caption: UNRESOLVED"):
        RENDERER["hydrate_text"]("{{LABEL}}", {"LABEL": "{{UNRESOLVED}}"}, substitute, "caption")


def test_closing_equation_label_and_citation_are_both_checked(tmp_path):
    chapter = tmp_path / "chapter.md"
    bibliography = tmp_path / "references.bib"
    bibliography.write_text("@article{source, title={Example}}\n", encoding="utf-8")

    chapter.write_text("$$ {#eq:example}\nx=y\n$$\n[@source]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unique closing label"):
        RENDERER["cross_reference_labels"]([chapter], bibliography)

    chapter.write_text("$$\nx=y\n$$ {#eq:example}\n[@eq:example; @typo]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown manuscript citations: typo"):
        RENDERER["cross_reference_labels"]([chapter], bibliography)

    chapter.write_text("$$\nx=y\n$$ {#eq:example}\n[@eq:example; @source]\n", encoding="utf-8")
    assert RENDERER["cross_reference_labels"]([chapter], bibliography) == {"eq:example"}


@pytest.mark.parametrize("published_copy", [False, True], ids=["staged", "published"])
def test_native_html_checks_relative_bundle_links(tmp_path, published_copy):
    bundle = tmp_path / "bundle"
    web = bundle / "web" if published_copy else tmp_path / "renderer"
    web.mkdir(parents=True)
    figures = bundle / "figures"
    figures.mkdir(parents=True)
    images = []
    for name in sorted(RENDERER["FIGURES"] | RENDERER["ABSTRACTS"] | {RENDERER["COVER"]}):
        (figures / name).touch()
        images.append(f'<img src="../figures/{name}" alt="Example">')
    for relative in ("models/perception.md", "traces/explore-averse.jsonl"):
        artifact = bundle / relative
        artifact.parent.mkdir(exist_ok=True)
        artifact.touch()
    (web / "index.html").write_text(
        '<h1 id="license-and-reuse">License and reuse</h1>\n'
        '<table id="tbl:notation"><caption>Notation</caption>'
        '<colgroup><col style="width: 10%"><col style="width: 90%"></colgroup></table>\n'
        '<a href="../models/perception.md">Model</a>\n'
        '<a href="../traces/explore-averse.jsonl">Trace</a>\n' + "\n".join(images),
        encoding="utf-8",
    )

    validate_web = RENDERER["validate_web"]
    validate_web(web, bundle, {"tbl:notation"}, ())
    (bundle / "traces/explore-averse.jsonl").unlink()

    with pytest.raises(ValueError, match=r"Broken HTML link.*explore-averse\.jsonl"):
        validate_web(web, bundle, {"tbl:notation"}, ())
