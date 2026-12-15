#!/usr/bin/env bash
# Run by `make check` after both PDFs are built. Fails on unresolved or
# duplicate labels, overfull lines, unsettled references, leftover TBD or ??,
# fonts that are not embedded or are Type 3, and a camera-ready over 9 pages.
# The PDF checks need poppler (pdftotext, pdfinfo, pdffonts) and are skipped
# if it is missing.
cd "$(dirname "$0")/.." || exit 1
status=0

for doc in full camera-ready; do
  if [ ! -f "$doc.log" ]; then
    echo "$doc: no log, run make first"; status=1; continue
  fi
  hits=$(grep -E 'undefined|multiply defined|Overfull|Rerun to get' "$doc.log")
  if [ -n "$hits" ]; then
    echo "$doc.log:"; echo "$hits" | sort | uniq -c; status=1
  else
    echo "$doc.log: no undefined or duplicate labels, no overfull lines"
  fi
done

notes=$(grep -n '\\sourav{' full.tex camera-ready.tex sections/*.tex appendix/*.tex shared/*.tex 2>/dev/null | grep -v 'newcommand' | grep -v ':[0-9]*:[[:space:]]*%')
if [ -n "$notes" ]; then
  echo "\\sourav notes left (remove before upload):"; echo "$notes"; status=1
fi

if command -v pdftotext >/dev/null 2>&1; then
  for doc in full camera-ready; do
    if pdftotext "$doc.pdf" - | grep -n 'TBD\|??'; then
      echo "$doc.pdf: leftover TBD or ??"; status=1
    fi
  done
fi

if command -v pdfinfo >/dev/null 2>&1 && command -v pdftotext >/dev/null 2>&1; then
  pages=$(pdfinfo camera-ready.pdf | awk '/^Pages:/{print $2}')
  echo "camera-ready.pdf: $pages pages (AAAI-27: 7 content pages + 2 for acknowledgments and references)"
  [ "$pages" -le 9 ] || status=1
  for p in $(seq 1 "$pages"); do
    if pdftotext -f "$p" -l "$p" camera-ready.pdf - | grep -qx 'Acknowledgments'; then
      echo "camera-ready.pdf: Acknowledgments start on page $p (the conclusion must end by page 7)"
      break
    fi
  done
fi

if command -v pdffonts >/dev/null 2>&1; then
  for doc in full camera-ready; do
    bad=$(pdffonts "$doc.pdf" | awk 'NR>2 && ($(NF-4)!="yes" || /Type 3/)')
    if [ -n "$bad" ]; then
      echo "$doc.pdf: fonts not embedded or Type 3:"; echo "$bad"; status=1
    else
      echo "$doc.pdf: all fonts embedded, no Type 3"
    fi
  done
fi

exit $status
