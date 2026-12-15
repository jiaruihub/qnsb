#!/usr/bin/env python3
"""Make the AAAI-27 camera-ready upload: `make aaai`, or
python3 tools/make_aaai_zip.py [OUT_DIR]   (default: dist/)

AAAI wants a source zip that compiles as is once unzipped, and earlier AAAI
author kits asked for a single .tex file without \\input. The package is:
  camera-ready.tex  one file: every \\input inlined, comments removed (the kit's
                    "DO NOT CHANGE THIS" lines are kept as they are), and the
                    appendix numbers written in as plain text, so it no longer
                    needs the xr package or appendices.aux
  camera-ready.bbl, refs.bib, aaai2027.sty, aaai2027.bst and the figures
It writes OUT_DIR/aaai_source.zip and OUT_DIR/aaai_camera_ready.pdf (the PDF
to upload). Until the full version is linked, the files are
named *_DRAFT instead. The script stops if a \\sourav note is left, if the
package does not compile after a fresh unzip to the same pages as the normal
build, or if a basic AAAI check fails.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(ROOT, 'dist')
SKIP = {'legacy', 'dist', '.git'}
BUILD_EXT = ('.aux', '.log', '.fls', '.fdb_latexmk', '.bbl', '.blg', '.out', '.synctex.gz')
BUILD_PDF = ('full.pdf', 'camera-ready.pdf')
# Commands the AAAI kit lists as not allowed in the final version.
BANNED = ['clearpage', 'newpage', 'pagebreak', 'columnsep', 'pagestyle', 'tiny']


def fail(msg):
    sys.exit(f'make_aaai_zip: {msg}')


def strip_comments(text, keep=None):
    """Remove LaTeX comments, as in make_arxiv_zip.py. Lines containing `keep`
    are left untouched."""
    out = []
    for line in text.split('\n'):
        if keep and keep in line:
            out.append(line)
            continue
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
    return '\n'.join(out)


def flatten(path, in_body):
    """Inline every \\input. A line `\\input{x}%` becomes the file's text. A line
    `\\input{x}` without % also gives TeX the space that its end of line would
    have produced (as \\space), so the result typesets exactly the same."""
    text = strip_comments(open(os.path.join(ROOT, path), encoding='utf-8').read(), keep='DO NOT CHANGE THIS')
    out = []
    for line in text.split('\n'):
        if '\\begin{document}' in line:
            in_body[0] = True
        m = re.fullmatch(r'\s*\\input\{([^}]+)\}(%?)\s*', line)
        if m:
            name = m.group(1) if m.group(1).endswith('.tex') else m.group(1) + '.tex'
            out.append(flatten(name, in_body).rstrip('\n'))
            if not m.group(2) and in_body[0]:
                out.append('\\space')
            continue
        if re.search(r'\\(input|include)\{', line):
            fail(f'{path}: put each \\input on a line of its own: {line.strip()}')
        out.append(line)
    return '\n'.join(out)


def run(cmd, cwd, allow_fail=False):
    r = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if r.returncode != 0 and not allow_fail:
        fail(f'{" ".join(cmd)} failed in {cwd}\n{r.stdout[-3000:]}')
    return r.stdout


def labels(aux):
    found = {}
    for name, num in re.findall(r'\\newlabel\{([^}]+)\}\{\{([^}]*)\}', open(aux, encoding='latin-1').read()):
        found[name] = num
    return found


def pages(pdf):
    out = run(['pdfinfo', pdf], os.path.dirname(pdf))
    return int(re.search(r'^Pages:\s+(\d+)', out, re.M).group(1))


def same_pages(a, b, tmp):
    """True if the two PDFs render to identical pixels at 150 dpi."""
    da, db = os.path.join(tmp, 'pa'), os.path.join(tmp, 'pb')
    for d, pdf in ((da, a), (db, b)):
        os.makedirs(d)
        run(['pdftoppm', '-r', '150', '-gray', pdf, os.path.join(d, 'p')], tmp)
    fa, fb = sorted(os.listdir(da)), sorted(os.listdir(db))
    return fa == fb and all(open(os.path.join(da, f), 'rb').read() == open(os.path.join(db, f), 'rb').read() for f in fa)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        build = os.path.join(tmp, 'build')
        shutil.copytree(ROOT, build, ignore=lambda d, names: [
            n for n in names if n in SKIP or (os.path.abspath(d) == ROOT and (n.endswith(BUILD_EXT) or n in BUILD_PDF))])
        run(['latexmk', '-pdf', '-interaction=nonstopmode', '-halt-on-error', 'full.tex'], build)
        run(['latexmk', '-pdf', '-interaction=nonstopmode', '-halt-on-error', 'camera-ready.tex'], build)
        appendix = labels(os.path.join(build, 'appendices.aux'))
        own = labels(os.path.join(build, 'camera-ready.aux'))

        tex = flatten('camera-ready.tex', [False])
        if re.search(r'\\sourav\{', tex):
            fail('a \\sourav note is still in the camera-ready text; remove it first')
        tex = tex.replace('\\usepackage{xr}\n', '').replace('\\externaldocument{appendices}\n', '')

        def ref(m):
            name = m.group(1)
            if name in own:
                return m.group(0)
            if name in appendix:
                # Braces keep the spacing that \ref gives: no kerning across it.
                return '{' + appendix[name] + '}'
            fail(f'\\ref{{{name}}} is defined in neither version')
        tex = re.sub(r'\\ref\{([^}]+)\}', ref, tex)
        if re.search(r'\\(eqref|pageref)\{([^}]+)\}', tex) and any(
                n in appendix and n not in own for n in re.findall(r'\\(?:eqref|pageref)\{([^}]+)\}', tex)):
            fail('use \\ref, not \\eqref or \\pageref, for appendix items in the main text')
        tex = tex.replace('\\bibliography{shared/refs}', '\\bibliography{refs}')
        tex = re.sub(r'\n{3,}', '\n\n', tex).strip('\n') + '\n'
        body = tex[tex.index('\\begin{document}'):]
        for cmd in BANNED:
            if re.search(r'\\' + cmd + r'\b', body):
                fail(f'the camera-ready uses \\{cmd}, which the AAAI kit does not allow')
        if re.search(r'\\(input|include|externaldocument)\b', tex):
            fail('the flattened file still has \\input, \\include or \\externaldocument')
        draft = 'TBD' in tex or not re.search(
            r'\\link\{(?:Full|Extended) version\}\{https://(?:'
            r'jiaruihub\.github\.io/qnsb/full\.pdf|'
            r'arxiv\.org/abs/\d{4}\.\d{4,5}(?:v\d+)?)\}', tex)

        src = os.path.join(tmp, 'src')
        os.makedirs(src)
        with open(os.path.join(src, 'camera-ready.tex'), 'w', encoding='utf-8') as f:
            f.write(tex)
        shutil.copy(os.path.join(build, 'camera-ready.bbl'), os.path.join(src, 'camera-ready.bbl'))
        shutil.copy(os.path.join(ROOT, 'shared', 'refs.bib'), os.path.join(src, 'refs.bib'))
        for f in ('aaai2027.sty', 'aaai2027.bst'):
            shutil.copy(os.path.join(ROOT, f), os.path.join(src, f))
        for name in sorted(set(re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}', tex))):
            name = name if os.path.splitext(name)[1] else name + '.pdf'
            os.makedirs(os.path.join(src, os.path.dirname(name)), exist_ok=True)
            shutil.copy(os.path.join(ROOT, name), os.path.join(src, name))
        files = sorted(os.path.relpath(os.path.join(d, f), src) for d, _, fs in os.walk(src) for f in fs)

        suffix = '_DRAFT' if draft else ''
        os.makedirs(OUT_DIR, exist_ok=True)
        zpath = os.path.join(OUT_DIR, f'aaai_source{suffix}.zip')
        with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED) as z:
            for f in files:
                z.write(os.path.join(src, f), f)

        # Unzip into a clean folder and compile the way AAAI would.
        check = os.path.join(tmp, 'check')
        with zipfile.ZipFile(zpath) as z:
            z.extractall(check)
        for cmd in (['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 'camera-ready.tex'],
                    ['bibtex', 'camera-ready'],
                    ['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 'camera-ready.tex'],
                    ['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 'camera-ready.tex']):
            run(cmd, check)
        log = open(os.path.join(check, 'camera-ready.log'), encoding='latin-1').read()
        if re.search(r'undefined|multiply defined|Overfull|Rerun to get', log):
            fail('the package compiles with warnings (undefined, duplicate, overfull or rerun)')
        pdf = os.path.join(check, 'camera-ready.pdf')
        if not same_pages(pdf, os.path.join(build, 'camera-ready.pdf'), tmp):
            fail('the package does not compile to the same pages as camera-ready.tex')
        n = pages(pdf)
        if n > 9:
            fail(f'{n} pages; AAAI-27 allows 7 content pages + 2 for acknowledgments and references')
        page1 = run(['pdftotext', '-f', '1', '-l', '1', pdf, '-'], check)
        if page1.count('Copyright ©') != 1:
            fail('page 1 must carry exactly one copyright notice')
        fonts = run(['pdffonts', pdf], check).split('\n')[2:]
        if any(l.split() and (l.split()[-5] != 'yes' or 'Type 3' in l) for l in fonts):
            fail('a font is not embedded or is Type 3')
        shutil.copy(pdf, os.path.join(OUT_DIR, f'aaai_camera_ready{suffix}.pdf'))

    print(f'make_aaai_zip: wrote {zpath} ({len(files)} files) and aaai_camera_ready{suffix}.pdf: '
          f'{n} pages, compiles from a fresh unzip to the same pages as camera-ready.tex')
    if draft:
        print('make_aaai_zip: DRAFT until the full version is linked')


if __name__ == '__main__':
    main()
