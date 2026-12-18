# Build the paper:   make          (main.pdf; rebuilds Fig. 1 only if its .tex is newer than its PDF)
#                    make fig1     (force a rebuild of figures/fig1_architecture.pdf; needs the helvetic fonts)
#                    make check    (lists remaining \todo placeholders, undefined refs/cites, overfull boxes)
#                    make clean
# Requires pdflatex + bibtex (TeX Live / BasicTeX). IEEEtran.cls/.bst and algorithm(icx) are bundled here.
export PATH := /Library/TeX/texbin:$(PATH)

LATEX  := pdflatex -interaction=nonstopmode -halt-on-error -file-line-error
BIBTEX := bibtex
FIG1   := figures/fig1_architecture.pdf
SRC    := main.tex $(wildcard sections/*.tex) $(wildcard refs.bib)

.PHONY: all fig1 check clean

all: main.pdf

main.pdf: $(SRC) | $(FIG1)
	$(LATEX) main >/dev/null || (tail -n 30 main.log; exit 1)
	-$(BIBTEX) main >/dev/null
	$(LATEX) main >/dev/null || (tail -n 30 main.log; exit 1)
	$(LATEX) main >/dev/null || (tail -n 30 main.log; exit 1)
	@echo "main.pdf: $$(pdfinfo main.pdf 2>/dev/null | awk '/^Pages/ {print $$2}') pages"

$(FIG1): figures/fig1_architecture.tex
	cd figures && $(LATEX) fig1_architecture.tex >/dev/null || (tail -n 30 fig1_architecture.log; exit 1)
	rm -f figures/fig1_architecture.aux figures/fig1_architecture.log

fig1:
	touch figures/fig1_architecture.tex
	$(MAKE) $(FIG1)

check: main.pdf
	@echo "== todo placeholders: $$(grep -o '\\todo{' main.tex sections/*.tex | wc -l | tr -d ' ')"
	@grep -n "undefined\|Citation .* undefined\|multiply defined" main.log || echo "== no undefined refs/citations"
	@grep -n "Overfull" main.log || echo "== no overfull boxes"

clean:
	rm -f main.aux main.bbl main.blg main.log main.out main.fls main.fdb_latexmk main.synctex.gz
