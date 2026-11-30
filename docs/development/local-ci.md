# Local continuous integration

The project has no hosted CI. `scripts/local_ci.sh` is the gate for every change and every release. It checks the committed `HEAD` of a clean checkout and refuses to run with uncommitted changes, so a result always names one exact commit.

## Run the checks

From the checkout:

```sh
scripts/local_ci.sh
```

This syncs the locked environment and runs lint, the format check, the test suite, `step-by-step validate`, strict validation of every native model, and two independent scientific builds compared as whole trees. With a warm package cache it took about 10 minutes on an Apple-silicon Mac, and it ends with `Local CI passed for <commit>. Receipt: <path>`.

Before a release, add the archived SPM witnesses and the rendered editions:

```sh
export TEMPLATE_ROOT="/absolute/path/to/prepared/template"
scripts/local_ci.sh --witnesses /absolute/path/to/spm-witnesses --render
```

`--witnesses` reruns both reference comparators and requires reports identical to the copies in `catalog/`. See the [numerical parity notes](../reproducibility/numerical-parity.md) for what they compare. `--render` builds the stable and literal editions, verifies each manifest against the commit, and packages the stable edition.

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

Check that `pandoc --version` reports 3.14 and that pandoc-crossref was built against the same Pandoc.

On Ubuntu 24.04:

```sh
sudo apt-get install -y --no-install-recommends \
  fonts-texgyre fonts-texgyre-math lmodern poppler-utils texlive-bibtex-extra \
  texlive-fonts-recommended texlive-latex-extra texlive-xetex
tools="$HOME/.local/share/step-by-step-gnn-tools"
mkdir -p "$tools/pandoc" "$tools/crossref" "$HOME/.local/bin"
curl --fail --location --output "$tools/pandoc.tar.gz" \
  https://github.com/jgm/pandoc/releases/download/3.14/pandoc-3.14-linux-amd64.tar.gz
curl --fail --location --output "$tools/pandoc-crossref.tar.xz" \
  https://github.com/lierdakil/pandoc-crossref/releases/download/v0.3.26/pandoc-crossref-Linux-X64.tar.xz
(cd "$tools" && sha256sum --check <<'CHECKSUMS'
c5f4720cdefb3f7bdc5d07202ef579feef0d1370773c873804dd8fdaa8c4f1b8  pandoc.tar.gz
83d09646629234dfcd3d267e28184f46b9d468e98508efb3542b014634bfe999  pandoc-crossref.tar.xz
CHECKSUMS
)
tar -xzf "$tools/pandoc.tar.gz" -C "$tools/pandoc" --strip-components=1
tar -xJf "$tools/pandoc-crossref.tar.xz" -C "$tools/crossref"
install -m 755 "$tools/pandoc/bin/pandoc" "$tools/crossref/pandoc-crossref" "$HOME/.local/bin/"
```
