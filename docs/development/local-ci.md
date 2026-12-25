# Local continuous integration

`scripts/local_ci.sh` is the gate for every change and every release. It checks the committed `HEAD` of a clean checkout and refuses to run with uncommitted changes, so a result always names one exact commit. Hosted GitHub Actions (`.github/workflows/ci.yml`) invokes the same script on pushes and pull requests to `main` on Python 3.14 and uv 0.13.6.

The hosted job runs the default arms only. `--witnesses` needs the archived Octave/SPM witness directory and `--render` needs `TEMPLATE_ROOT` plus XeLaTeX and Pandoc, so those release arms remain explicit local prerequisites. No Julia, Octave, SPM or TeX toolchain is required for the hosted default gate or the scientific checks. The hosted suite still validates the bounded parts of the parity evidence on every push and pull request: the schemas, revisions, seeds, witness names, and hashes of the four `catalog/spm-*.json` reports, including the recorded hash of `spm-figure17-inputs.json`, without needing the private witness archive.

## Run the checks

From the checkout:

```sh
scripts/local_ci.sh
```

This syncs the locked environment and runs lint, the format check, the test suite, `step-by-step validate`, strict validation of every native model, and two independent scientific builds compared as whole trees. Use this gate for routine changes. The build comparison measures repeatability on the runner executing the gate. With a warm package cache it took about 10 minutes on an Apple-silicon Mac, and it ends with `Local CI passed for <commit>. Receipt: <path>`.

The [public link tests](../../tests/test_documentation_links.py) check relative
links and images in checkout guides, including the manuscript README, the
Institute sidecar, the GNN guide and the skills bundle. A local file only
counts if Git tracks it. For example, a public guide can link to the script
that generates a report and give the output path in code formatting.
The chapters themselves use paths relative to the built manuscript.

### Reproduce the archived reports

Before a release, add the archived SPM witnesses and the rendered editions:

```sh
export TEMPLATE_ROOT="/absolute/path/to/prepared/template"
scripts/local_ci.sh --witnesses /absolute/path/to/spm-witnesses --render
```

`--witnesses` reruns both reference comparators, then uses `cmp` to check
both reports, the random tapes, and the Figure 17 inputs against `catalog/`.
A comparator's `passed` field records acceptance against its discrete checks
and numerical tolerances. The witness gate also requires all four files to
match byte for byte.
[Numerical parity notes](../reproducibility/numerical-parity.md#check-the-archived-witnesses)

The published bundle's `artifacts.json` records CPython 3.14.10 on macOS arm64
for the archived Python build. A CPython 3.14.10 replay on Linux x86-64 passed
the first numerical comparator and reproduced `spm-uniforms.json` byte for byte.
Its `spm-parity.json` differed at 454 numeric values, with a largest absolute
difference of `1.14e-7` between report values. The report failed `cmp`, which
stopped the release gate before a qualifying receipt could be written.
[Published v1.0.0 bundle](https://github.com/ActiveInferenceInstitute/Step_By_Step_Active_Inference/releases/tag/v1.0.0)

`--render` needs the witness checks to pass before building the stable and
literal editions. The renderer checks both the staged HTML and the copy in
each bundle. After verifying each manifest against the commit, the gate runs
the [edition link tests](../../tests/rendered_edition.py). Each authored file
link and image must appear in order under the same chapter heading in
the standalone and combined HTML. The reading guide must link to the
repository specified in the publication metadata. On temporary copies,
the tests swap links to different trials or tables, move the appendix
notes link into Downloads and remove the repository link from each view.
For the hint-first trace, the Figure 5 CSV and the beliefs plate, the native
validator must name each missing file and pass again after restoration.
The gate packages the stable edition.
[Release reproduction issue #2](https://github.com/ActiveInferenceInstitute/Step_By_Step_Active_Inference/issues/2)

## Receipts

A passing run writes `<commit>.json`, recording the commit, its tree, the steps that passed, and the uv, Python and platform versions. With `--render` it also writes `<commit>.zip`, the packaged stable edition.

The harness uses the first receipt directory supplied by `--receipts DIR`,
`STEP_BY_STEP_CI_RECEIPTS`, or `${XDG_CACHE_HOME:-$HOME/.cache}/step-by-step-gnn/ci`.
Choose a directory outside the checkout.

A run that fails prints the failing step, writes no receipt, and keeps its build logs in the temporary directory it names. A shorter run never replaces a receipt for the same commit that records more steps. The script checks for the tools it needs before it starts, and voids the result if `HEAD` moves while it runs. If any check changes a tracked file, the run fails.

## Install the rendering tools

The scientific checks need only [uv](https://docs.astral.sh/uv/). Rendering also needs XeLaTeX, the TeX Gyre OpenType and math fonts, BibTeX, Poppler, Pandoc 3.14 and pandoc-crossref 0.3.26, and the pinned renderer described in the [README](../../README.md#build-the-manuscript).

On macOS with Homebrew:

```sh
brew install pandoc pandoc-crossref poppler
brew install --cask mactex-no-gui
```

Check that `pandoc --version` reports 3.14 and that
`pandoc-crossref --version` reports a build against Pandoc 3.14.

On Ubuntu 24.04, use the Linux archive from the
[pandoc-crossref v0.3.26b release](https://github.com/lierdakil/pandoc-crossref/releases/tag/v0.3.26b).
Its executable reports pandoc-crossref v0.3.26 built with Pandoc 3.14. The Linux
archive under the original v0.3.26 tag was built with Pandoc 3.12.1.

```sh
sudo apt-get install -y --no-install-recommends \
  fonts-texgyre fonts-texgyre-math lmodern poppler-utils texlive-bibtex-extra \
  texlive-fonts-recommended texlive-latex-extra texlive-xetex
tools="$HOME/.local/share/step-by-step-gnn-tools"
mkdir -p "$tools/pandoc" "$tools/crossref" "$HOME/.local/bin"
curl --fail --location --output "$tools/pandoc.tar.gz" \
  https://github.com/jgm/pandoc/releases/download/3.14/pandoc-3.14-linux-amd64.tar.gz
curl --fail --location --output "$tools/pandoc-crossref.tar.xz" \
  https://github.com/lierdakil/pandoc-crossref/releases/download/v0.3.26b/pandoc-crossref-Linux-X64.tar.xz
(cd "$tools" && sha256sum --check <<'CHECKSUMS'
c5f4720cdefb3f7bdc5d07202ef579feef0d1370773c873804dd8fdaa8c4f1b8  pandoc.tar.gz
4ba5c4b2e265a72f6f7eff490d7e4f17dbffd0e24be8fad45121b060f91aa8c9  pandoc-crossref.tar.xz
CHECKSUMS
)
tar -xzf "$tools/pandoc.tar.gz" -C "$tools/pandoc" --strip-components=1
tar -xJf "$tools/pandoc-crossref.tar.xz" -C "$tools/crossref"
install -m 755 "$tools/pandoc/bin/pandoc" "$tools/crossref/pandoc-crossref" "$HOME/.local/bin/"
"$HOME/.local/bin/pandoc" --version
"$HOME/.local/bin/pandoc-crossref" --version
```
