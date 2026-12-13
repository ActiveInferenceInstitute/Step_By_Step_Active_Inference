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


def test_opening_plate_uses_the_static_joint_and_a_separate_hmm():
    import numpy as np

    from step_by_step.plots_overview import CHAPTER_ABSTRACTS, render_chapter
    from step_by_step.simulations import run_scenario

    assert RENDERER["OPENING"][1:] == tuple(f"{stem}.png" for stem in CHAPTER_ABSTRACTS)
    results = {key: run_scenario(key, 0) for key in ("perception-figure5", "hmm")}
    update, cost, history = render_chapter("beliefs", results).axes
    np.testing.assert_allclose(
        [bar.get_height() for bar in update.patches], [0.5, 0.5, 9 / 11, 2 / 11]
    )
    beliefs, values = cost.lines[0].get_data()
    assert beliefs[np.argmin(values)] == pytest.approx(9 / 11)
    assert min(values) == pytest.approx(-np.log(0.55))
    # Check both boundaries directly from the joint, avoiding zero times log zero.
    np.testing.assert_allclose(values[[0, -1]], -np.log([0.10, 0.45]))
    np.testing.assert_allclose(history.lines[0].get_ydata(), [0.9, 81 / 82])
    np.testing.assert_allclose(history.lines[1].get_ydata(), [81 / 82, 81 / 82])


def test_opening_check_rejects_swapped_or_missing_graphics(tmp_path):
    from types import SimpleNamespace

    from PIL import Image

    web = tmp_path / "index.html"
    images = []
    tags = []
    for number, name in enumerate(RENDERER["OPENING"]):
        image = Image.new("RGB", (5, 7), color=(30 * number, 0, 0))
        image.save(tmp_path / name)
        images.append(SimpleNamespace(images=[SimpleNamespace(image=image)]))
        tags.append(f'<img src="{name}" alt="Plate {number}">')
    document = SimpleNamespace(pages=[*images, SimpleNamespace(images=[])])
    verify = RENDERER["verify_opening"]
    web.write_text("".join(tags), encoding="utf-8")
    verify(document, web, tmp_path)
    document.pages[1], document.pages[2] = document.pages[2], document.pages[1]
    with pytest.raises(ValueError, match="PDF page 2 differs"):
        verify(document, web, tmp_path)
    web.write_text("".join(reversed(tags)), encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected HTML image"):
        verify(document, web, tmp_path)
    web.write_text("".join(tags[:-1]), encoding="utf-8")
    with pytest.raises(ValueError, match="Incomplete opening"):
        verify(document, web, tmp_path)


@pytest.mark.parametrize("language", ["sh", "csv"])
def test_plain_examples_preserve_input_and_latex(language):
    fence = "`" * 3
    body = f"\nleft,1,hint\n{fence}\n{fence}{{=latex}}\n"
    assert RENDERER["plain_examples"](fence + language + body) == fence + "text" + body
