# TinyTeX fica fora do PATH do sistema (ver D023).
TEXBIN ?= $(HOME)/Library/TinyTeX/bin/universal-darwin
export PATH := $(TEXBIN):$(PATH)

# Figuras geradas pelos notebooks; figuras/ fica fora do Git (licença dos dados, D002).
FIGURES := 05_far_miss_curve.png 08_far_by_lighting.png

.PHONY: pdf figures clean

pdf: figures
	$(TEXBIN)/latexmk main.tex

figures: $(addprefix figuras/,$(FIGURES))

figuras/%.png: ../outputs/figures/%.png
	mkdir -p figuras
	cp $< $@

clean:
	$(TEXBIN)/latexmk -C main.tex
