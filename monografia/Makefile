# TinyTeX fica fora do PATH do sistema (ver D023).
TEXBIN ?= $(HOME)/Library/TinyTeX/bin/universal-darwin
export PATH := $(TEXBIN):$(PATH)

.PHONY: pdf clean

pdf:
	$(TEXBIN)/latexmk main.tex

clean:
	$(TEXBIN)/latexmk -C main.tex
