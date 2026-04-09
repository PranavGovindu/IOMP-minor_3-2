#!/usr/bin/env bash
set -euo pipefail

pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
cp main.pdf fog_dehazing_paper.pdf
