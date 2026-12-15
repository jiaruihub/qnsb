# Building the paper

[AAAI paper](camera-ready.pdf) · [Full paper with Appendices A–K](../full.pdf) · [Experiment code and results](../README.md)

Both PDFs use the same [abstract](shared/abstract.tex), [author information](shared/frontmatter.tex), [main sections](sections/) and [bibliography](shared/refs.bib). Edit those files once for both versions. The [appendices](appendix/) appear only in the full paper.

## Build and check

Install TeX Live with pdfLaTeX, BibTeX and latexmk. For packaging and PDF checks, install Python 3 and Poppler (`pdftotext`, `pdftoppm`, `pdfinfo` and `pdffonts`). Run the following commands from this directory.

```bash
make check       # Build both versions and check labels, page count, fonts and line breaks
make full        # Build the extended version only
make arxiv       # Build and check an arXiv source ZIP and PDF in dist/
make aaai        # Build and check the proceedings source ZIP and PDF in dist/
make clean       # Remove intermediate TeX files, keeping the PDFs
```

[full.tex](full.tex) writes appendix labels to `appendices.aux`. [camera-ready.tex](camera-ready.tex) reads those labels with the `xr` package. The Makefile and [latexmkrc](latexmkrc) build the full version first. If compiling by hand, follow the same order. On Overleaf, choose either file as the main document.

## Figures

The [figures](figures/) directory contains the reviewed inputs, so the paper builds without running the simulations. Run `python3 tools/make_coherence_window.py` here to regenerate the TikZ drawing for Figure 1. Figure S1 is written directly in [restart_balance.tex](figures/restart_balance.tex).

From the **repository root**, `make figures` redraws all eight experimental plots from the saved data in the separate [output directory](../figures/). To replace the manuscript plots and rebuild both papers, run `make refresh-paper` there. It checks that each plot uses outlined text before copying it.

## Updating the links and preparing uploads

The [AAAI source](camera-ready.tex) lists the repository and the [full PDF on GitHub](https://jiaruihub.github.io/qnsb/full.pdf) separately. GitHub Pages serves `full.pdf` directly from the root of `main`. Keep the filename and the Pages source unchanged so the printed address stays valid. Run `make paper` from the repository root to check both builds and copy the full paper to that location. The PDF inside the manuscript directory is an intermediate build. The full version includes its own appendices and lists only the code URL.

- `make aaai` writes a self-contained LaTeX file with the appendix references resolved. The script compiles a fresh extraction and compares the rendered pages with the working build. Output names end in `_DRAFT` if the full-version link is missing or still contains a placeholder.
- `make arxiv` includes the sources and figures used by [full.tex](full.tex) and a compiled bibliography. It checks the extracted source with pdfLaTeX alone and compares the resulting text against the normal build.

Neither command submits files. The [AAAI style](aaai2027.sty) and [bibliography style](aaai2027.bst) come from the author kit.
