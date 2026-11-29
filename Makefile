# A teljes folyamat egy paranccsal: make all  (Windows-on: a lépések egyenként is futtathatók, lásd README)
PY = .venv/Scripts/python.exe

all: scrape chunk index evaluate

scrape:
	$(PY) -m src.scrape
chunk:
	$(PY) -m src.chunk
index:
	$(PY) -m src.index
evaluate:
	$(PY) -m src.evaluate

.PHONY: all scrape chunk index evaluate
