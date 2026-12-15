#!/usr/bin/env python3
"""Make the arXiv upload from full.tex: `make arxiv`, or
python3 tools/make_arxiv_zip.py [OUT.zip]   (default: dist/arxiv_source.zip)

The zip holds only what full.tex needs: the .tex files with comments removed
(arXiv makes the source public), the figures, the AAAI style files and
full.bbl (arXiv does not run BibTeX). The script compiles the zip contents in
a clean folder the way arXiv does (pdflatex only) and stops if the result does
not match a normal build of full.tex.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(ROOT, 'dist', 'arxiv_source.zip')


def strip_comments(text):
    """Remove LaTeX comments. A line that is only a comment is dropped. An inline
    comment after white space is dropped with that space; one that follows text
    directly keeps its % sign, so a % that joins lines still joins them."""
    out = []
    for line in text.split('\n'):
        i, cut = 0, None
        while i < len(line):
            if line[i] == '\\':
                i += 2
                continue
            if line[i] == '%':
                cut = i
                break
            i += 1
        if cut is None:
            out.append(line)
        elif line[:cut].strip() == '':
            continue
        elif line[cut - 1] in ' \t':
            out.append(line[:cut].rstrip())
        else:
            out.append(line[:cut + 1])
    return re.sub(r'\n{3,}', '\n\n', '\n'.join(out))


def tex_files():
    """full.tex and every .tex file it reads, following \\input and \\include."""
    seen, todo = [], ['full.tex']
    while todo:
        f = todo.pop(0)
        if f in seen:
            continue
        seen.append(f)
        text = strip_comments(open(os.path.join(ROOT, f), encoding='utf-8').read())
        for name in re.findall(r'\\(?:input|include)\{([^}]+)\}', text):
            todo.append(name if name.endswith('.tex') else name + '.tex')
    return seen


def figures(files):
    names = set()
    for f in files:
        text = strip_comments(open(os.path.join(ROOT, f), encoding='utf-8').read())
        for name in re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}', text):
            names.add(name if os.path.splitext(name)[1] else name + '.pdf')
    return sorted(names)


def run(cmd, cwd):
    r = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if r.returncode != 0:
        sys.exit(f'make_arxiv_zip: {" ".join(cmd)} failed in {cwd}\n{r.stdout[-3000:]}')
    return r.stdout


def pdf_text(path):
    return subprocess.run(['pdftotext', '-layout', path, '-'], capture_output=True, text=True).stdout


def main():
    files = tex_files()
    for f in files:
        if re.search(r'\\sourav\{', strip_comments(open(os.path.join(ROOT, f), encoding='utf-8').read())):
            sys.exit(f'make_arxiv_zip: {f} still has a \\sourav note; remove it first')
    figs = figures(files)
    extra = ['aaai2027.sty', 'aaai2027.bst']
    with tempfile.TemporaryDirectory() as tmp:
        build, src = os.path.join(tmp, 'build'), os.path.join(tmp, 'src')
        # 1. Normal build (with BibTeX) of the full sources, for full.bbl and as the reference.
        for f in files + figs + extra + ['shared/refs.bib']:
            os.makedirs(os.path.dirname(os.path.join(build, f)) or build, exist_ok=True)
            shutil.copy(os.path.join(ROOT, f), os.path.join(build, f))
        run(['latexmk', '-pdf', '-interaction=nonstopmode', '-halt-on-error', 'full.tex'], build)
        # 2. The upload: comments removed, full.bbl added, no .bib.
        for f in files:
            os.makedirs(os.path.dirname(os.path.join(src, f)) or src, exist_ok=True)
            text = strip_comments(open(os.path.join(ROOT, f), encoding='utf-8').read())
            with open(os.path.join(src, f), 'w', encoding='utf-8') as fh:
                fh.write(text.strip('\n') + '\n')
        for f in figs + extra:
            os.makedirs(os.path.dirname(os.path.join(src, f)) or src, exist_ok=True)
            shutil.copy(os.path.join(ROOT, f), os.path.join(src, f))
        shutil.copy(os.path.join(build, 'full.bbl'), os.path.join(src, 'full.bbl'))
        upload = sorted(os.path.relpath(os.path.join(d, f), src)
                        for d, _, fs in os.walk(src) for f in fs)
        if sum(1 for f in upload if f.endswith('.tex') and '\\documentclass' in
               open(os.path.join(src, f), encoding='utf-8').read()) != 1:
            sys.exit('make_arxiv_zip: exactly one .tex file must contain \\documentclass')
        # 3. Compile the upload as arXiv does: pdflatex only, in a clean copy.
        check = os.path.join(tmp, 'check')
        shutil.copytree(src, check)
        for _ in range(3):
            run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 'full.tex'], check)
        log = open(os.path.join(check, 'full.log'), encoding='latin-1').read()
        if re.search(r'undefined|multiply defined|Rerun to get', log):
            sys.exit('make_arxiv_zip: the upload compiles with undefined references or needs reruns')
        if pdf_text(os.path.join(check, 'full.pdf')) != pdf_text(os.path.join(build, 'full.pdf')):
            sys.exit('make_arxiv_zip: the upload does not compile to the same text as full.tex')
        # 4. Zip.
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        if os.path.exists(OUT):
            os.remove(OUT)
        with zipfile.ZipFile(OUT, 'w', zipfile.ZIP_DEFLATED) as z:
            for f in upload:
                z.write(os.path.join(src, f), f)
        shutil.copy(os.path.join(check, 'full.pdf'), os.path.splitext(OUT)[0] + '.pdf')
    print(f'make_arxiv_zip: wrote {OUT} ({len(upload)} files) and its PDF; '
          'it compiles with pdflatex alone to the same text as full.tex')


if __name__ == '__main__':
    main()