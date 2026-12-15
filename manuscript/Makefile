# Build both versions. camera-ready.tex reads appendix numbers from
# appendices.aux, which the full.tex build writes, so full.tex goes first.

LATEXMK ?= latexmk
FLAGS = -pdf -interaction=nonstopmode -halt-on-error -file-line-error

.PHONY: all full camera-ready check arxiv aaai clean distclean

all: camera-ready

full:
	$(LATEXMK) $(FLAGS) full.tex

camera-ready: full
	$(LATEXMK) $(FLAGS) camera-ready.tex

check: all
	bash tools/check.sh

# arXiv upload: dist/arxiv_source.zip (and dist/arxiv_source.pdf to look at)
arxiv:
	python3 tools/make_arxiv_zip.py

# AAAI upload: dist/aaai_source.zip and dist/aaai_camera_ready.pdf (*_DRAFT until the full version is linked)
aaai:
	python3 tools/make_aaai_zip.py

clean:
	$(LATEXMK) -c full.tex camera-ready.tex
	rm -f appendices.aux *.bbl

distclean: clean
	rm -f full.pdf camera-ready.pdf
	rm -rf dist