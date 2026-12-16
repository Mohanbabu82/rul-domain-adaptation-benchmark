#!/bin/bash
# usage: compile.sh SRC_DIR MAIN(no .tex) [OUT_PDF]
set -e
SRC="$1"; MAIN="$2"; OUT="$3"
D=$(mktemp -d)
(cd "$SRC" && find . -type f \( -name '*.tex' -o -name '*.bib' -o -name '*.pdf' -o -name '*.png' \) ! -path '*/.*' ! -path './literature_review*' ! -name "$MAIN.pdf" -exec cp --parents {} "$D" \;)
run(){ (cd "$D" && system='{$TEXMFSYSVAR,$TEXMFDIST}/web2c{/$engine,}' && export openin_any=p openout_any=p parse_first_line=f MKTEXFMT=0 MKTEXTEX=0 TEXFORMATS="$system" MFBASES="$system" && "$@"); }
run pdflatex -no-shell-escape -interaction=nonstopmode $MAIN.tex >/dev/null || true
if grep -q '\\bibdata' "$D/$MAIN.aux"; then run bibtex $MAIN > "$D/bibtex.out" || true; fi
run pdflatex -no-shell-escape -interaction=nonstopmode $MAIN.tex >/dev/null || true
run pdflatex -no-shell-escape -interaction=nonstopmode $MAIN.tex >/dev/null || true
echo "BUILD_DIR=$D"
grep -E '^!|Warning: (Citation|Reference)|undefined|Overfull' "$D/$MAIN.log" | sort | uniq -c | head -20 || true
[ -f "$D/bibtex.out" ] && (grep -iE 'warning|error' "$D/bibtex.out" | head) || true
pdfinfo "$D/$MAIN.pdf" | grep Pages
if [ -n "$OUT" ]; then rm -f "$OUT"; cp "$D/$MAIN.pdf" "$OUT"; fi
