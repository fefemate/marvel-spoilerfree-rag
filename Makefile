# A feldolgozás és a mérés újrafuttatása egy paranccsal: make all (Linux/macOS; Windows-on a lépések egyenként, lásd README).
# A wiki újbóli letöltése (make scrape) szándékosan nincs benne: a rögzített data/raw/ adja a reprodukálható eredményt.
PY = python   # az aktivált .venv Pythonja

all: chunk index evaluate

scrape:
	$(PY) -m src.scrape
chunk:
	$(PY) -m src.chunk
index:
	$(PY) -m src.index
evaluate:
	$(PY) -m src.evaluate

.PHONY: all scrape chunk index evaluate
