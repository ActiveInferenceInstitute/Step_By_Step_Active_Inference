"""Build and validate the two manuscript editions with the pinned Template renderer."""

import json
import os
import re
import shutil
import subprocess
from argparse import SUPPRESS, ArgumentParser
from csv import DictReader
from dataclasses import replace
from hashlib import sha256
from html.parser import HTMLParser
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote, unquote, urlsplit

TEMPLATE_REVISION = "ea8d0d47339fdc59b9447a5331569fa91a90426b"
PROJECT = "step-by-step-active-inference"
MANUSCRIPT = Path(__file__).resolve().parents[1] / "docs" / "manuscript"
FIGURES = {f"figure-{number:02d}.png" for number in range(1, 18)} | {"figure-a1.png"}
COVER = "graphical-abstract.png"
OPENING = (
    COVER,
    "abstract-beliefs.png",
    "abstract-behavior.png",
    "abstract-auditory.png",
    "abstract-fitting.png",
)
ABSTRACTS = set(OPENING[1:])
CROSSREF = r"(?:eq|fig|tbl|def|prop|thm|lem|cor|rem|axiom|claim|ex):[a-z][a-z0-9_]*"
TOKEN = re.compile(r"\{\{([A-Z][A-Z0-9_]*)\}\}")
DISPLAY_END = re.compile(r"\$\$\s+\{#(eq:[a-z][a-z0-9_]*)\}")
FORMAL_ENVIRONMENTS = {
    "def": "Definition",
    "prop": "Proposition",
    "thm": "Theorem",
    "lem": "Lemma",
    "cor": "Corollary",
    "rem": "Remark",
    "axiom": "Axiom",
    "claim": "Claim",
    "ex": "Example",
}
FIGURE17_MODES = {
    "stable": ("stabilized GNN", "native-stable"),
    "literal": ("literal SPM replay", "archived-spm-literal"),
}


class ManuscriptPage(HTMLParser):
    """Read the same links, identifiers, and image alternatives a browser sees."""

    def __init__(self, source: Path):
        super().__init__()
        self.identifiers: set[str] = set()
        self.links: list[str] = []
        self.reading_order: list[tuple[str, str]] = []
        self.images: set[str] = set()
        self.sources: list[str] = []
        self.feed(source.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, tag, attributes):
        attrs = dict(attributes)
        if identifier := attrs.get("id"):
            self.identifiers.add(identifier)
            if tag == "h1":
                self.reading_order.append(("h1", identifier))
        if tag == "a" and attrs.get("href"):
            self.reading_order.append(("href", attrs["href"]))
        for name in ("href", "src"):
            if reference := attrs.get(name):
                self.links.append(reference)
        if tag == "img":
            source = attrs.get("src", "")
            if not source or not (attrs.get("alt") or "").strip():
                raise ValueError("An HTML manuscript image lacks a source or text alternative")
            self.sources.append(source)
            self.reading_order.append(("src", source))
            name = Path(urlsplit(source).path).name
            self.images.add(COVER if source == "assets/paper-cover.png" else name)


def validate_web(web_dir: Path, bundle: Path, labels: set[str], notices: tuple[str, ...]) -> None:
    pages = {path: ManuscriptPage(path) for path in web_dir.glob("*.html")}
    index = web_dir / "index.html"
    if index not in pages or pages[index].images != FIGURES | ABSTRACTS | {COVER}:
        raise ValueError(
            "The combined HTML must contain every numbered figure and graphical abstract"
        )
    if missing := labels - pages[index].identifiers:
        raise ValueError(f"Missing rendered cross-reference targets: {', '.join(sorted(missing))}")
    html = index.read_text(encoding="utf-8")
    if TOKEN.search(html):
        raise ValueError("An unresolved manuscript variable reached the rendered HTML")
    if "license-and-reuse" not in pages[index].identifiers:
        raise ValueError("The HTML edition must contain its license section")
    flowed = " ".join(html.split())  # the HTML writer wraps long lines
    if absent := [notice for notice in notices if notice not in flowed]:
        raise ValueError(f"The HTML edition must state: {'; '.join(absent)}")
    notation_columns = re.search(
        r'<table id="tbl:notation"[^>]*>\s*<caption>.*?</caption>\s*<colgroup>(.*?)</colgroup>',
        html,
        re.DOTALL,
    )
    widths = re.findall(r"width:\s*(\d+)%", notation_columns[1]) if notation_columns else []
    if len(widths) != 2 or not 8 <= int(widths[0]) <= 15:
        raise ValueError("The notation table must reserve a narrow Symbol column")
    for path, page in pages.items():
        for link in page.links:
            uri = urlsplit(link)
            if uri.scheme in {"https", "http", "mailto", "data"}:
                continue
            if uri.scheme or uri.netloc or uri.path.startswith("/"):
                raise ValueError(f"Unexpected HTML link in {path.name}: {link}")
            destination = (
                (bundle / "web" / unquote(uri.path)).resolve()
                if uri.path
                else bundle / "web" / path.name
            )
            if not destination.is_relative_to(bundle):
                raise ValueError(f"HTML link leaves its bundle: {link}")
            if destination.is_relative_to(bundle / "web"):
                target = web_dir / destination.relative_to(bundle / "web")
            else:
                target = destination
            if not target.is_file():
                raise ValueError(f"Broken HTML link in {path.name}: {link}")
            if (
                uri.fragment
                and target in pages
                and unquote(uri.fragment) not in pages[target].identifiers
            ):
                raise ValueError(f"Broken HTML section link in {path.name}: {link}")


def source_digest(paths: list[Path]) -> str:
    digest = sha256()
    for path in sorted(paths):
        digest.update(path.name.encode())
        digest.update(b"\0")
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def artifact_index(bundle: Path) -> str:
    lines = [
        "# Data and trace downloads {#downloads .unnumbered}",
        "",
        (
            "Keep the bundle directories together when opening the HTML edition. "
            "The coverage ledger describes which outputs use published numerical inputs, reconstructed "
            "conditions or a synthetic example."
        ),
        "",
        (
            "**Course files.** [Panel coverage](../coverage.json) · "
            "[Learning modules](../lessons.json) · [Artifact hashes](../artifacts.json) · "
            "[Teaching behavior CSV](../data/synthetic-behavior.csv)"
        ),
        "",
        (
            "**Comparison with SPM.** [Numerical report](../spm-parity.json) · "
            "[Uniform draws](../spm-uniforms.json) · [Reproduction notes](../numerical-parity.md)"
        ),
        "",
        (
            "**Figure 17.** [Numerical comparison](../spm-figure17.json) · "
            "[Replay inputs](../spm-figure17-inputs.json) · "
            "[Native results](../data/figure17-run.json)"
        ),
        "",
    ]
    witnesses = sorted((bundle / "spm-witnesses").glob("*.mat"))
    if witnesses:
        lines.append(
            "**Raw SPM witnesses.** "
            + " · ".join(f"[{path.stem}](../spm-witnesses/{path.name})" for path in witnesses)
        )
        lines.append("")
    vector_figures = {
        COVER: "Cover",
        "abstract-beliefs.png": "Beliefs abstract",
        "abstract-behavior.png": "Behavior abstract",
        "abstract-auditory.png": "Auditory abstract",
        "abstract-fitting.png": "Fitting abstract",
        **{name: f"Source figure {name[7:-4].lstrip('0').upper()}" for name in sorted(FIGURES)},
    }
    links = [
        f"[{label}](../figures/{Path(name).with_suffix('.svg').name})"
        for name, label in vector_figures.items()
    ]
    lines.append("**Scalable figures (SVG).** " + " · ".join(links))
    lines.append("")
    for name, heading, suffix in (
        ("models", "GNN model specifications", ".md"),
        ("compiled-models", "GNN parser and POMDP exports", ".json"),
        ("initial-inference", "Initial-observation message passing", ".jsonl"),
        ("traces", "Inference traces", ".jsonl"),
        ("auditory-projections", "Auditory activity projections", ".csv"),
        ("tables", "Tables", ".csv"),
    ):
        paths = sorted((bundle / name).glob(f"*{suffix}"))
        if not paths:
            raise ValueError(f"The bundle contains no {heading.lower()}")
        links = [
            f"[{path.stem.replace('-', ' ').replace('_', ' ')}](../{name}/{quote(path.name)})"
            for path in paths
        ]
        lines.append(f"**{heading}.** " + " · ".join(links))
        lines.append("")
    return "\n".join(lines)


def notation_variables(notation: list[dict[str, str]]) -> dict[str, str]:
    keys = [entry["key"] for entry in notation]
    if (
        not keys
        or len(set(keys)) != len(keys)
        or any(not re.fullmatch(r"[A-Z][A-Z0-9_]*", key) for key in keys)
    ):
        raise ValueError("The notation registry must have unique uppercase keys")
    for row in notation:
        if any(
            not row[field].strip() or re.search(r"[|$\r\n]", row[field])
            for field in ("symbol", "meaning")
        ):
            raise ValueError(f"Invalid notation entry: {row['key']}")
    return {
        **{f"SYMBOL_{row['key']}": row["symbol"] for row in notation},
        **{f"NOTATION_{row['key']}": f"${row['symbol']}$" for row in notation},
        "NOTATION_ROWS": "\n".join(f"| ${row['symbol']}$ | {row['meaning']} |" for row in notation),
    }


def hint_count(bundle: Path, scenario: str) -> str:
    with (bundle / "summaries" / f"{scenario}.csv").open(encoding="utf-8", newline="") as stream:
        hints = [row["hint"] for row in DictReader(stream)]
    if not hints or set(hints) - {"True", "False"}:
        raise ValueError(f"The {scenario} summary must report a hint indicator for each trial")
    return str(hints.count("True"))


def manuscript_variables(source: Path, bundle: Path, settings: dict) -> dict[str, str]:
    notation = json.loads((source / "notation.json").read_text(encoding="utf-8"))
    lessons = json.loads((bundle / "lessons.json").read_text(encoding="utf-8"))
    scenario = json.loads((bundle / "scenarios" / "figure17.json").read_text(encoding="utf-8"))
    figure17 = json.loads((bundle / "data" / "figure17-run.json").read_text(encoding="utf-8"))
    figure17_report = json.loads((bundle / "spm-figure17.json").read_text(encoding="utf-8"))
    mode = scenario["bma_mode"]
    if mode not in FIGURE17_MODES:
        raise ValueError(f"Unknown manuscript Figure 17 averaging mode: {mode!r}")
    label, evidence_source = FIGURE17_MODES[mode]
    averaged = figure17["group"]["averaged"]
    verified_seed = figure17_report["results_by_seed"].get(str(figure17["seed"]), {})
    draws = len(averaged["model_indices"])
    if (
        scenario["seed"] != figure17["seed"]
        or not figure17_report["passed"]
        or not verified_seed.get("passed")
        or mode != figure17["bma_mode"]
        or mode != averaged["mode"]
        or evidence_source != scenario["bma_evidence_source"]
        or evidence_source != averaged["evidence_source"]
        or not draws
        or draws != averaged["uniform_draws_used"]
        or draws != len(averaged["draws"])
    ):
        raise ValueError("Figure 17 manuscript metadata must match the bundled native run")
    with (bundle / "summaries" / "perception-figure5.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        state_one = next((row for row in DictReader(stream) if row["state"] == "state 1"), None)
    if state_one is None:
        raise ValueError("The Figure 5 summary has no first-state result for the cover")
    prior, posterior = (float(state_one[key]) for key in ("prior", "posterior"))
    if not all(0 <= value <= 1 for value in (prior, posterior)):
        raise ValueError("Figure 5 probabilities must lie in the unit interval")
    return {
        **notation_variables(notation),
        "FIGURE5_STATIC_PRIOR": f"{prior:.2f}",
        "FIGURE5_STATIC_POSTERIOR": f"{posterior:.2f}",
        "FIGURE10_RS3_HINTS": hint_count(bundle, "learning-rs3"),
        "FIGURE10_RS4_HINTS": hint_count(bundle, "learning"),
        "FIGURE11_RS3_HINTS": hint_count(bundle, "reversal-rs3"),
        "FIGURE11_RS4_HINTS": hint_count(bundle, "reversal"),
        "FIGURE17_BMA_LABEL": label,
        "FIGURE17_BMA_DRAWS": f"{draws:,}",
        "FIGURE17_SEED": str(figure17["seed"]),
        "SPM_COMPARISON_ROWS": "\n".join(
            (
                parity_rows(bundle / "spm-parity.json"),
                figure17_parity_rows(figure17_report),
            )
        ),
        "CURRICULUM_ROWS": "\n".join(
            f"| [{lesson['title']}](#{lesson['anchor']}) | {lesson['source']} | `{identifier}` |"
            for identifier, lesson in lessons.items()
        ),
        "REFERENCE_DOI": settings["paper"]["reference_tutorial_doi"],
        "CONTENT_LICENSE": settings["publication"]["content_license"],
        "CODE_LICENSE": settings["publication"]["code_license"],
        "LICENSE_LINE": license_line(settings),
        "CITE_AS": cite_as(settings),
        "REPOSITORY_URL": settings["publication"]["repository"],
        "NUMBERED_FIGURES": str(len(FIGURES | ABSTRACTS)),
        "TRACE_DOWNLOADS": str(len(list((bundle / "traces").glob("*.jsonl")))),
        "TABLE_DOWNLOADS": str(len(list((bundle / "tables").glob("*.csv")))),
    }


def parity_rows(path: Path) -> str:
    report = json.loads(path.read_text(encoding="utf-8"))

    def count_trials(records):
        return sum(row["trials"] for row in records)

    def max_error(records, field=None):
        return max(
            value["max_abs"]
            for row in records
            for key, value in row["metrics"].items()
            if field is None or key == field
        )

    flat, auditory = report["flat"], report["auditory"]
    fit = report["fitting_replays"]
    erp = max(max_error(auditory, channel) for channel in ("upper signed ERP", "lower signed ERP"))
    rows = [
        f"| Flat explore, learning, reversal | {len(flat)} cases, {count_trials(flat)} trials | All discrete values exact. Maximum continuous error {max_error(flat):.2g}. |",
        f"| Hierarchical auditory | {len(auditory)} cases, {count_trials(auditory)} trials | Discrete values exact. Centered upper score error {max_error(auditory, 'upper G across active policies'):.2g}. ERP sample error {erp:.2g}. |",
        f"| Observed-action likelihood | {len(fit)} conditioned or outcome-only replays | Maximum log-likelihood error {max_error(fit, 'scored_action_log_likelihood'):.2g}. |",
        f"| Variational Newton inversion | Two- and three-parameter fits on the same eight trials | Maximum evidence error {max_error(report['optimizers'], 'variational_log_evidence'):.2g}. |",
        f"| Two-model random-effects comparison | One matrix of log evidences for six participants | Maximum error {max_error([report['bms']]):.2g}. |",
    ]
    if (supplement := report.get("supplement")) is not None:
        rows.append(
            f"| Deterministic companion examples | {len(supplement['metrics'])} checked fields | Maximum error {max_error([supplement]):.2g}. |"
        )
    if (peb := report.get("peb")) is not None:
        rows.append(
            f"| Full group empirical Bayes | Six individual posteriors and one design | Maximum tested numerical error {max_error([peb]):.2g}. |"
        )
    if (group := report.get("automatic_group")) is not None:
        searches = [case["search"] for case in group["cases"]]
        averages = [run for case in group["cases"] for run in case["averages"]]
        rows.extend(
            (
                f"| Automated group reduction | Exhaustive and greedy searches | Search decisions exact. Maximum evidence error {max_error(searches, 'candidate_log_evidence'):.2g}. |",
                f"| Stochastic group averaging | {sum(run['trials'] for run in averages):,} draws over two Octave seeds | Sampled models exact. Maximum coefficient draw error {max_error(averages, 'aligned_draws'):.2g}. |",
            )
        )
    if (alternate := report.get("alternate_seed")) is not None:
        rows.append(
            f"| Independent dynamics replay | {count_trials(alternate['cases'])} trials at seed {alternate['seed']} | Discrete values exact. Continuous outputs within the same tolerances. |"
        )
    return "\n".join(rows)


def figure17_parity_rows(report: dict) -> str:
    checks = [row for seed in report["results_by_seed"].values() for row in seed["checks"]]
    individual = [row for row in checks if "posterior_center" in row["metrics"]]
    groups = [row for row in checks if row["id"] == "peb-bmr-bma"]
    trials = sum(row["trials"] for row in individual)
    evidence = max(row["metrics"]["variational_free_energy"]["max_abs"] for row in individual)
    draws = sum(row["metrics"]["bma_sample_models"]["values"] for row in groups)
    stable_error = max(row["metrics"]["bma_sample_draws"]["max_abs"] for row in groups)
    literal_error = max(row["metrics"]["bma_literal_sample_draws"]["max_abs"] for row in groups)
    return "\n".join(
        (
            f"| Figure 17 generation and inversion | {len(individual)} fits, {trials} generated trials | Exact generated histories. Maximum fit evidence difference {evidence:.2g}. |",
            f"| Figure 17 stabilized GNN averaging | {len(groups)} group fits, {draws:,} draws | Exact model selections against factorized Octave replay. Maximum coefficient draw difference {stable_error:.2g}. |",
            f"| Figure 17 literal SPM averaging | Same group fits, {draws:,} draws | Exact model selections against stock Octave. Maximum coefficient draw difference {literal_error:.2g}. |",
        )
    )


def license_line(settings: dict) -> str:
    """The one-line notice printed on the PDF cover and at the top of the HTML edition."""
    publication = settings["publication"]
    return f"Course content {publication['content_license']} · Code {publication['code_license']}"


def cite_as(settings: dict) -> str:
    paper, author = settings["paper"], settings["authors"][0]
    doi = settings["publication"].get("doi")
    locator = f", [doi:{doi}](https://doi.org/{doi})" if doi else ""
    return (
        f"Cite this edition as {author['name']}, *{paper['title']}: {paper['subtitle']}*, "
        f"version {paper['version']}{locator}."
    )


def cover_markdown(settings: dict) -> str:
    cover = settings["paper"]["cover"]
    author = settings["authors"][0]
    doi = settings["paper"]["reference_tutorial_doi"]
    edition = settings["publication"].get("doi")
    orcid = author["orcid"]
    return "\n".join(
        (
            "# About the cover {#graphical-abstract .unnumbered}",
            "",
            f"{author['affiliation']} · [ORCID {orcid}](https://orcid.org/{orcid})",
            "",
            *((f"[DOI: {edition}](https://doi.org/{edition})", "") if edition else ()),
            f"[Reference tutorial DOI {doi}](https://doi.org/{doi})",
            "",
            f"[{license_line(settings)}](#license-and-reuse)",
            "",
            cover["caption"],
            "",
        )
    )


def cross_reference_labels(inputs: list[Path], bibliography: Path) -> set[str]:
    sections = [path.read_text(encoding="utf-8") for path in inputs]
    text = "\n".join(sections)
    labels = re.findall(rf"\{{[^}}\n]*?#({CROSSREF})(?=[\s}}])", text)
    if len(labels) != len(set(labels)):
        raise ValueError("The manuscript contains duplicate cross-reference labels")
    refs = set(re.findall(rf"@({CROSSREF})\b", text, flags=re.IGNORECASE))
    refs = {ref.lower() for ref in refs}
    if missing := refs - set(labels):
        raise ValueError(f"Unknown manuscript references: {', '.join(sorted(missing))}")
    equations = []
    for path, section in zip(inputs, sections, strict=True):
        opened = False
        for line in section.splitlines():
            if not line.startswith("$$"):
                continue
            if not opened and line.strip() == "$$":
                opened = True
            elif opened and (end := DISPLAY_END.fullmatch(line.strip())):
                equations.append(end[1])
                opened = False
            else:
                raise ValueError(
                    f"Every displayed equation requires a unique closing label in {path.name}"
                )
        if opened:
            raise ValueError(f"Unclosed display equation in {path.name}")
    if set(equations) != {key for key in labels if key.startswith("eq:")}:
        raise ValueError("Every equation label must belong to a numbered display")
    keys = re.findall(
        r"^\s*@\w+\s*\{\s*([^,\s]+)\s*,",
        bibliography.read_text(encoding="utf-8"),
        re.MULTILINE,
    )
    if len(keys) != len({key.casefold() for key in keys}):
        raise ValueError("The manuscript bibliography contains duplicate keys")
    citations = {
        cite
        for cite in re.findall(r"(?<![\w./])@([a-zA-Z][a-zA-Z0-9:_-]*)", text)
        if not re.fullmatch(CROSSREF, cite, flags=re.IGNORECASE)
    }
    if missing := citations - set(keys):
        raise ValueError(f"Unknown manuscript citations: {', '.join(sorted(missing))}")
    return set(labels)


def native_reference_numbers(pdf_dir: Path, web_index: Path, labels: set[str]) -> dict[str, int]:
    """Verify compiled LaTeX counters against the corresponding numbered HTML anchors."""
    aux = (pdf_dir / "_combined_manuscript.aux").read_text(encoding="utf-8")
    log = (pdf_dir / "_combined_manuscript.log").read_text(encoding="utf-8")
    tex = (pdf_dir / "_combined_manuscript.tex").read_text(encoding="utf-8")
    html = web_index.read_text(encoding="utf-8")
    pdf_labels = dict(re.findall(rf"\\newlabel\{{({CROSSREF})\}}\{{\{{(\d*)\}}", aux))
    if missing := labels - pdf_labels.keys():
        raise ValueError(f"Missing compiled PDF reference targets: {', '.join(sorted(missing))}")
    if re.search(
        r"Warning: (?:(?:Reference|Citation) .* undefined|There were undefined (?:references|citations))",
        log,
    ):
        raise ValueError("The final LaTeX pass reported an unresolved reference or citation")

    numbered = {}
    for kind in ("eq", "fig", "tbl", *FORMAL_ENVIRONMENTS):
        expected = sorted(label for label in labels if label.startswith(kind + ":"))
        numbers = []
        for label in expected:
            pdf_number = pdf_labels[label]
            markup = rf'id="{re.escape(label)}"[^>]*>'
            if kind == "eq":
                markup += r".*?\\qquad\{\((\d+)\)\}\\\]"
            elif kind in {"fig", "tbl"}:
                tag, title = ("figcaption", "Figure") if kind == "fig" else ("caption", "Table")
                markup += rf".*?<{tag}[^>]*>\s*{title}\s+(\d+):"
            else:
                title = FORMAL_ENVIRONMENTS[kind]
                markup += rf".*?<strong>\s*{title}\s+(\d+)\b"
                # Crossref writes these numbers in the heading text. The TeX
                # label is a hyperlink target without a counter in the .aux.
                heading = re.search(
                    rf"\\label\{{{re.escape(label)}\}}\s*\\textbf\{{{title}\s+(\d+)\b",
                    tex,
                )
                pdf_number = heading[1] if heading else ""
            web_number = re.search(markup, html, flags=re.DOTALL)
            if not web_number or web_number[1] != pdf_number:
                raise ValueError(f"PDF and HTML numbering differ for {label}")
            number = int(web_number[1])
            numbered[label] = number
            numbers.append(number)
        if sorted(numbers) != list(range(1, len(expected) + 1)):
            raise ValueError(f"Non-contiguous native counter for {kind}")
    return numbered


def template_python() -> tuple[Path, Path]:
    configured = os.environ.get("TEMPLATE_ROOT")
    if not configured:
        raise ValueError("Set TEMPLATE_ROOT to the prepared, pinned docxology/template checkout")
    root = Path(configured)
    if not root.is_absolute():
        raise ValueError("TEMPLATE_ROOT must be an absolute path")
    root = root.resolve(strict=True)
    git_env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--verify", "HEAD"],
        env=git_env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    if result.stdout.strip() != TEMPLATE_REVISION:
        raise ValueError(f"docxology/template must be checked out at {TEMPLATE_REVISION}")
    result = subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "status",
            "--porcelain",
            "--",
            "infrastructure",
            "pyproject.toml",
            "uv.lock",
        ],
        env=git_env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    if result.stdout.strip():
        raise ValueError("The pinned Template renderer source has local changes")
    interpreter = root / ".venv" / "bin" / "python"
    if not interpreter.is_file():
        raise ValueError("Prepare the renderer environment with uv sync --locked in TEMPLATE_ROOT")
    return root, interpreter


def hydrate_text(text, variables, substitute, name):
    keys = set(TOKEN.findall(text))
    hydrated, missing = substitute(text, variables)
    unresolved = set(missing) | set(TOKEN.findall(hydrated))
    unresolved.update(key for key in keys if not variables.get(key, "").strip())
    if unresolved:
        raise ValueError(
            f"Unresolved manuscript variables in {name}: {', '.join(sorted(unresolved))}"
        )
    return hydrated, sorted(keys)


def verify_opening(pdf, web_index: Path, figures: Path) -> None:
    """Bind the first five PDF and HTML images to the same ordered native plots."""
    from PIL import Image

    sources = ManuscriptPage(web_index).sources
    if len(sources) < len(OPENING) or len(pdf.pages) <= len(OPENING):
        raise ValueError("Incomplete opening pages")
    for page, name in enumerate(OPENING):
        original = figures / name
        image_path = unquote(urlsplit(sources[page]).path)
        html_image = web_index.parent / image_path
        if html_image.read_bytes() != original.read_bytes():
            raise ValueError(f"Unexpected HTML image at position {page + 1}, expected {name}")
        images = pdf.pages[page].images
        if len(images) != 1:
            raise ValueError(f"Expected exactly one graphic on PDF page {page + 1}")
        with Image.open(original) as png:
            embedded = images[0].image
            if (
                embedded.size != png.size
                or embedded.convert("RGB").tobytes() != png.convert("RGB").tobytes()
            ):
                raise ValueError(f"PDF page {page + 1} differs from {name}")


def plain_examples(markdown: str) -> str:
    """Typeset shell and CSV examples without Pandoc's colour-coded syntax."""
    return re.sub(r"^```(?:sh|csv)$", "```text", markdown, flags=re.MULTILINE)


def style_edition(path: Path) -> None:
    """Apply the print palette to the pinned web theme, leaving the content intact."""

    def tint(match):
        token = match.group().lower()
        if token in {"#5b6ee0", "#3498db", "#1f6f8b"}:
            return "#a50f0f"
        if token == "#7e8ce8":
            return "#ff9999"
        red, green, blue = bytes.fromhex(token[1:])
        tone = round((299 * red + 587 * green + 114 * blue) / 1000)
        return "#" + f"{tone:02x}" * 3

    def palette(style):
        return re.sub(r"#[0-9a-fA-F]{6}\b", tint, style.group())

    html = path.read_text(encoding="utf-8")
    result = re.sub(r"<style>.*?</style>", palette, html, flags=re.DOTALL)
    path.write_text(result, encoding="utf-8")


def render_native(bundle: Path, work: Path) -> None:
    import yaml
    from infrastructure.rendering import RenderingConfig, RenderManager, substitute_manuscript_text
    from pypdf import PdfReader

    # The renderer creates auxiliary Markdown, LaTeX, and composition evidence
    # beside its outputs. Keep all of that inside this one build's workspace.
    source = work / "manuscript"
    output = work / "output"
    shutil.copytree(MANUSCRIPT, source, ignore=shutil.ignore_patterns(".DS_Store", "README.md"))
    (source / "90_downloads.md").write_text(artifact_index(bundle), encoding="utf-8")
    figures = output / "figures"
    shutil.copytree(bundle / "figures", figures)
    inputs = sorted(source.glob("[0-9][0-9]_*.md"))
    settings = yaml.safe_load((source / "config.yaml").read_text(encoding="utf-8"))
    inputs = [*(source / name for name in settings["paper"]["frontmatter"]), *inputs]
    variables = manuscript_variables(source, bundle, settings)
    variable_keys = {}
    cover = settings["paper"]["cover"]
    for field in ("caption", "alt"):
        name = f"config.yaml:paper.cover.{field}"
        cover[field], keys = hydrate_text(cover[field], variables, substitute_manuscript_text, name)
        if keys:
            variable_keys[name] = keys
    for path in [*inputs, source / "preamble.md"]:
        hydrated, keys = hydrate_text(
            path.read_text(encoding="utf-8"), variables, substitute_manuscript_text, path.name
        )
        hydrated = plain_examples(hydrated)
        path.write_text(hydrated, encoding="utf-8")
        if keys:
            variable_keys[path.name] = keys
    # Both title-page and web layout resolve the configuration on disk.
    (source / "config.yaml").write_text(
        yaml.safe_dump(settings, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    labels = cross_reference_labels(inputs, source / "references.bib")
    web_cover = source / "00_graphical_abstract.md"
    web_cover.write_text(cover_markdown(settings), encoding="utf-8")
    config = replace(
        RenderingConfig.from_project_config(settings),
        manuscript_dir=str(source),
        output_dir=str(output),
        figures_dir=str(figures),
        pdf_dir=str(output / "pdf"),
        web_dir=str(output / "web"),
    )
    manager = RenderManager(config, manuscript_dir=source, figures_dir=figures)
    pdf_path = manager.render_combined_pdf(inputs, source, project_name=PROJECT)
    web_path = manager.render_combined_web([web_cover, *inputs], source, project_name=PROJECT)
    for page in web_path.parent.glob("*.html"):
        style_edition(page)
    pdf = PdfReader(pdf_path, strict=True)
    cover_text = pdf.pages[0].extract_text()
    author = settings["authors"][0]
    notices = (
        variables["LICENSE_LINE"],
        *((f"DOI: {edition}",) if (edition := settings["publication"].get("doi")) else ()),
    )
    cover_required = (
        author["name"],
        author["affiliation"],
        author["orcid"],
        f"Reference tutorial DOI {variables['REFERENCE_DOI']}",
        *notices,
    )
    if (
        len(pdf.pages) < 8
        or any(value not in cover_text for value in cover_required)
        or not pdf.pages[0].images
    ):
        raise ValueError("The PDF must contain the graphical abstract and complete cover metadata")
    if sum(len(page.images) for page in pdf.pages) < len(FIGURES | ABSTRACTS | {COVER}):
        raise ValueError("The PDF must contain every numbered figure and graphical abstract")
    if any(TOKEN.search(page.extract_text()) for page in pdf.pages):
        raise ValueError("An unresolved manuscript variable reached the rendered PDF")
    validate_web(web_path.parent, bundle, labels, notices)
    numbers = native_reference_numbers(pdf_path.parent, web_path, labels)

    pdf_dir = bundle / "pdf"
    web_dir = bundle / "web"
    pdf_dir.mkdir(exist_ok=True)
    web_dir.mkdir(exist_ok=True)
    final_pdf = Path("pdf") / f"{PROJECT}.pdf"
    shutil.copy2(pdf_path, bundle / final_pdf)
    # The pages load their fonts from a script beside them, so the assets travel with the pages.
    output_pages = [
        path.relative_to(web_path.parent)
        for path in sorted(web_path.parent.rglob("*"))
        if path.is_file() and (path.suffix in {".html", ".ico"} or path.parent.name == "assets")
    ]
    for page in output_pages:
        (web_dir / page).parent.mkdir(exist_ok=True)
        shutil.copy2(web_path.parent / page, web_dir / page)
    outputs = [final_pdf, *(Path("web") / page for page in output_pages)]
    # Check the published copy as well: a file left behind by the copy breaks only the bundle.
    validate_web(web_dir, bundle, labels, notices)
    verify_opening(pdf, web_dir / "index.html", bundle / "figures")
    variable_bytes = (
        json.dumps(variables, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode()
    (bundle / "manuscript-variables.json").write_bytes(variable_bytes)
    report = {
        "renderer": "https://github.com/docxology/template",
        "revision": TEMPLATE_REVISION,
        "manuscript_inputs_sha256": source_digest(
            [
                *inputs,
                web_cover,
                source / "config.yaml",
                source / "preamble.md",
                source / "references.bib",
                source / "notation.json",
            ]
        ),
        "manuscript_variables_sha256": sha256(variable_bytes).hexdigest(),
        "manuscript_variable_keys": variable_keys,
        "numbered_elements": sorted(labels),
        "native_reference_numbers": numbers,
        "graphical_abstract": f"figures/{COVER}",
        "figures": len(FIGURES),
        "opening_images": list(OPENING),
        "pdf_pages": len(pdf.pages),
        "files": {
            path.as_posix(): sha256((bundle / path).read_bytes()).hexdigest() for path in outputs
        },
    }
    (bundle / "render.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle", type=Path, required=True, help="Absolute path to the staging bundle"
    )
    parser.add_argument("--native-work", type=Path, help=SUPPRESS)
    args = parser.parse_args()
    if not args.bundle.is_absolute():
        parser.error("--bundle must be an absolute path")
    bundle = args.bundle.resolve(strict=True)
    if missing := (FIGURES | set(OPENING)) - {
        path.name for path in (bundle / "figures").glob("*.png")
    }:
        parser.error(f"missing bundle figures: {', '.join(sorted(missing))}")
    if not (bundle / "coverage.json").is_file():
        parser.error("missing bundle coverage.json")
    if args.native_work:
        render_native(bundle, args.native_work)
        return 0
    if not shutil.which("pandoc-crossref"):
        parser.error("pandoc-crossref is required for native equation, figure, and table numbering")
    root, interpreter = template_python()
    environment = {
        key: value for key, value in os.environ.items() if key not in {"PYTHONPATH", "PYTHONHOME"}
    }
    environment.setdefault("SOURCE_DATE_EPOCH", "1643932800")
    with TemporaryDirectory(prefix=".render-", dir=bundle.parent) as work:
        result = subprocess.run(
            [
                str(interpreter),
                "-B",
                "-P",
                str(Path(__file__).resolve()),
                "--bundle",
                str(bundle),
                "--native-work",
                work,
            ],
            env=environment,
            cwd=root,
            stdin=subprocess.DEVNULL,
            timeout=600,
            check=False,
        )
    return result.returncode


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        raise SystemExit(f"Manuscript render failed: {error}") from error
