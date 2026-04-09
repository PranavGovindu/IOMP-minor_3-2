# Fog Dehazing Paper

This folder contains the research-style LaTeX paper for the fog-removal project.

## Main files

- `main.tex`: entry point
- `sections/`: paper sections
- `figures/`: embedded figures used in the paper
- `refs.bib`: bibliography database
- `build.sh`: local build script

## Build

```bash
cd /home/pranav/minor32/paper/fog_dehazing
./build.sh
```

This runs:

1. `pdflatex main.tex`
2. `bibtex main`
3. `pdflatex main.tex`
4. `pdflatex main.tex`

The compiled PDF is written to:

- `main.pdf`
- `fog_dehazing_paper.pdf`
