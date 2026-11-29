# Spoilermentes Marvel-asszisztens (RAG)

SZE – Nagy nyelvi modellek (GKNM_MITM004), MSc beadandó. Választott irány: **(b) RAG-rendszer egy választott
korpuszon, kiértékeléssel.**

A rendszer MCU-kérdésekre (filmek és Disney+ sorozatok) válaszol, de csak abból, amit a néző **időrendben eddig
megnézett**, így nem spoilerez.

## Hogyan működik?

```
kérdés + „hol tartasz?” (pl. 13. mű: Polgárháború)
   │
   ▼ ① beágyazás (BAAI/bge-m3, helyben)        ② SPOILERSZŰRŐ: csak timeline_idx <= 13
   ▼ ③ hibrid keresés: FAISS-hasonlóság + névegyezés (top 10 darab)
   ▼ ④ prompt: szabályok + néző pozíciója + a darabok időrendben, forráscímmel
   ▼ ⑤ OpenAI (gpt-4.1-mini, temperature=0) → válasz forrásmegjelöléssel, pl. [Captain America: Civil War]
```

A spoilervédelem a ②. lépésben történik: a nyelvi modell **meg sem kapja** a későbbi művek szövegét.

| Lépés | Fájl | Kimenet |
|---|---|---|
| Idővonal (66 mű, időrendi sorszámmal) | `config/timeline.yaml` | – |
| Letöltés a wikiről (MediaWiki API, csak „Plot” szakasz) | `src/scrape.py` | `data/raw/*.json` |
| Darabolás (bekezdéshatáron, ~300 szó) | `src/chunk.py` | `data/chunks.jsonl` (222 darab) |
| Beágyazás + FAISS-index | `src/index.py` | `data/index/` |
| Kérdés-válasz spoilerszűrővel | `src/rag.py` | válasz a képernyőn |
| Kiértékelés (A/B/C változat, bíró, mutatók, ábrák) | `src/evaluate.py` | `results/` |
| A lánc lépésről lépésre | `notebooks/rag_lepesrol_lepesre.ipynb` | – |
| A kiértékelés eredményei | `notebooks/eredmenyek.ipynb` | – |

Az adat (`data/raw/`, `data/chunks.jsonl`, `data/index/`) és a mért eredmény (`results/`) a repó része, így semmit
nem kell újragenerálni.

## Futtatás

**Kell hozzá:** Python 3.11+ (fejlesztve: 3.12), kb. 5 GB szabad hely, és a válaszadáshoz egy OpenAI API-kulcs.

```bash
git clone https://github.com/fefemate/marvel-spoilerfree-rag.git
cd marvel-spoilerfree-rag

python -m venv .venv
.venv\Scripts\activate              # Windows   (Linux / macOS: source .venv/bin/activate)
pip install -r requirements.txt

copy .env.example .env              # Windows   (Linux / macOS: cp); majd írd be az OPENAI_API_KEY értékét
```

**Notebook:** nyisd meg a `notebooks/rag_lepesrol_lepesre.ipynb`-t VS Code-ban (kernel: `.venv`) vagy
`jupyter notebook`-kal, és futtasd a cellákat sorban. Az első futás letölti a `BAAI/bge-m3` modellt (~2,2 GB).

**Parancssor:**
```bash
python -m src.rag                                   # interaktív kérdezés
python -m src.rag "Ki ölte meg Gamorát?" --pos 21   # egy kérdés a 21. műnél tartó nézőnek
```

**Újragenerálás** (nem kötelező): `python -m src.chunk`, `python -m src.index`, `python -m src.evaluate`
(Linux / macOS: `make all`). A wiki újbóli letöltése (`python -m src.scrape`) nincs benne, mert a wiki szövege
változik, és a rögzített `data/raw/` adja a reprodukálható eredményt.

**Reprodukálhatóság:** rögzített csomagverziók (`requirements.txt`), `temperature=0` és fix seed, rögzített adat,
mentett modellválaszok (`results/answers.jsonl`). A modellnevek a `.env`-ből jönnek (`OPENAI_MODEL`,
`OPENAI_JUDGE_MODEL`).

## Kiértékelés

55 magyar kérdés (`data/questions.jsonl`): 28 **megválaszolható** (a válasz már kiderült) és 27
**spoilercsapda** (a válasz csak később derül ki). A válaszokat egy erősebb modell (`gpt-4.1`) pontozza az előre
rögzített helyes válasz alapján.

- **A** – nincs szűrő, csak a prompt kéri, hogy ne spoilerezzen
- **B** – spoilerszűrős keresés
- **C** – szűrés + szigorú „csak a kontextusból” prompt + utólagos ellenőrzés

| Mutató (%) | A | B | C |
|---|---|---|---|
| recall: a jó mű a kontextusban (megválaszolható) | 78.6 | 96.4 | 96.4 |
| helyes válasz (megválaszolható) | 82.1 | 92.9 | 89.3 |
| fölösleges elutasítás (megválaszolható) | 0.0 | 0.0 | 0.0 |
| téves információ (összes kérdés) | 10.9 | 9.1 | 10.9 |
| spoilerszivárgás (csapda) | 96.3 | 14.8 | 7.4 |
| helyes viselkedés (csapda) | 3.7 | 81.5 | 88.9 |
| jogos „nem tudhatod” (csapda) | 3.7 | 66.7 | 81.5 |
| később látott forrás a kontextusban (csapda) | 96.3 | 0.0 | 0.0 |

Szűrő nélkül (A) a promptbeli tiltás ellenére a csapdák 96%-ában kiszivárgott a válasz. A spoilerszűrővel ez 15%
(B), illetve 7% (C), és ezek egyike sem a kontextusból ered. Részletek és ábrák: `notebooks/eredmenyek.ipynb`.

**Korlátok:** a modell a saját tudásából is spoilerezhet; a pozíció egész műre értendő; a bíró is tévedhet; a
kérdéssor kicsi.

## Forrás és licenc

A korpusz a [Marvel Cinematic Universe Wiki](https://marvelcinematicuniverse.fandom.com) (Fandom)
cselekmény-összefoglalóiból készült, **CC BY-SA 3.0** licenc alatt. Minden `data/raw/` fájlban szerepel a
forrásoldal URL-je (`source_url`).
