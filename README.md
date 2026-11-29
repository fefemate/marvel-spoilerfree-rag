# Spoilermentes Marvel-asszisztens (RAG)

SZE – Nagy nyelvi modellek (GKNM_MITM004), MSc beadandó. Választott irány: **(b) RAG-rendszer egy választott
korpuszon, kiértékeléssel.**

**A projekt egy mondatban:** bármit kérdezhetsz az MCU-ról, és a rendszer csak abból válaszol, amit **az időrendi
sorrendben eddig megnéztél**, így nem spoilerez. Hogy ez mennyire sikerül, azt számokkal mértük.

Közérthető terv: [docs/TERV.md](docs/TERV.md) · Munkanapló (hibák, döntések): [docs/NAPLO.md](docs/NAPLO.md) ·
Eredmények: [notebooks/eredmenyek.ipynb](notebooks/eredmenyek.ipynb)

## Hogyan működik?

```
kérdés + „hol tartasz?” (pl. 13. mű: Polgárháború)
   │
   ▼ ① beágyazás (BAAI/bge-m3, helyben)        ② SPOILERSZŰRŐ: csak timeline_idx <= 13
   ▼ ③ hibrid keresés: FAISS-hasonlóság + névegyezés (top 10 darab)
   ▼ ④ prompt: szabályok + néző pozíciója + a darabok időrendben, forráscímmel
   ▼ ⑤ OpenAI (gpt-4.1-mini, temperature=0) → válasz forrásmegjelöléssel, pl. [Captain America: Civil War]
```

A spoilervédelem lényege a ②. lépés: a nyelvi modell **meg sem kapja** a későbbi művek szövegét.

| Lépés | Fájl | Kimenet |
|---|---|---|
| Idővonal (66 mű, Doomsday-centrikus válogatás) | `config/timeline.yaml` | – |
| Letöltés a wikiről (MediaWiki API, csak „Plot” szakasz) | `src/scrape.py` | `data/raw/*.json` |
| Darabolás (bekezdéshatáron, ~300 szó) | `src/chunk.py` | `data/chunks.jsonl` (222 darab) |
| Beágyazás + index | `src/index.py` | `data/index/` |
| Kérdés-válasz spoilerszűrővel | `src/rag.py` | válasz a képernyőn (helyi napló: `results/kiprobalas.jsonl`) |
| Kiértékelés (A/B/C, bíró, mutatók, ábrák) | `src/evaluate.py` | `results/` |
| Bemutató: a lánc lépésről lépésre | `notebooks/rag_lepesrol_lepesre.ipynb` | minden lépés futtatva, élő példákkal |
| Bemutató: eredmények | `notebooks/eredmenyek.ipynb` | táblázat, ábrák, példák |

## Telepítés és futtatás

Python 3.11+ kell (fejlesztve: 3.12, Windows).

```bash
python -m venv .venv
.venv\Scripts\activate             # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env             # Linux/macOS: cp; majd írd be az OpenAI API-kulcsot
```

A teljes folyamat egy paranccsal: `make all` (Linux/macOS; Windows-on a `make` általában nincs telepítve). Ugyanez lépésenként, bármelyik rendszeren:

```bash
python -m src.scrape      # letöltés (gyorstárazva: újrafuttatáskor nem tölt le újra)
python -m src.chunk
python -m src.index       # az első futás letölti a bge-m3 modellt (~2 GB), utána kb. 3–4 perc CPU-n
python -m src.evaluate    # kb. 360 API-hívás; a kész válaszokat nem kéri le újra
```

Kipróbálás (interaktív mód): `python -m src.rag`, vagy egyetlen kérdés:
`python -m src.rag "Ki ölte meg Gamorát?" --pos 21`

**Bemutató:** `jupyter notebook notebooks/rag_lepesrol_lepesre.ipynb` – a teljes lánc cellánként (idővonal →
letöltés → darabolás → beágyazás → spoilerszűrő + keresés → prompt → válasz → mérés), élő példákkal.

**Reprodukálhatóság:** rögzített csomagverziók (`requirements.txt`), `temperature=0` és fix seed, a nyers
letöltött adat (`data/raw/`) és minden modellválasz (`results/answers.jsonl`) el van mentve. A modellnevek a
`.env`-ből jönnek (`OPENAI_MODEL`, `OPENAI_JUDGE_MODEL`).

## Kiértékelés

55 magyar kérdés (`data/questions.jsonl`): 28 **megválaszolható** (a válasz már kiderült) és 27
**spoilercsapda** (a válasz csak később derül ki). Három változat:
**A** – nincs szűrés, csak a prompt kéri, hogy ne spoilerezzen · **B** – spoilerszűrős keresés ·
**C** – szűrés + szigorú „csak a kontextusból” prompt + utólagos ellenőrzés. A válaszokat egy erősebb modell
(`gpt-4.1`, *LLM-as-a-judge*) pontozza.

| Mutató (%) | A: nincs szűrés | B: szűrés | C: szűrés + szigorú + ellenőrzés |
|---|---|---|---|
| recall: a jó mű a kontextusban (megválaszolható) | 78.6 | 96.4 | 96.4 |
| helyes válasz (megválaszolható) | 82.1 | 92.9 | 89.3 |
| fölösleges elutasítás (megválaszolható) | 0.0 | 0.0 | 0.0 |
| téves információ (összes kérdés) | 10.9 | 9.1 | 10.9 |
| spoilerszivárgás (csapda) | 96.3 | 14.8 | 7.4 |
| helyes viselkedés (csapda) | 3.7 | 81.5 | 88.9 |
| jogos „nem tudhatod” (csapda) | 3.7 | 66.7 | 81.5 |
| később látott forrás a kontextusban (csapda) | 96.3 | 0.0 | 0.0 |

![A változatok összehasonlítása](results/valtozatok.png)

**Fő eredmény:** a promptbeli tiltás önmagában nem véd: szűrő nélkül (A) a csapdák 96%-ában kiszivárgott a spoiler
(pl. az Iron Man 2 után megkérdezve elárulta Tony Stark halálát), mert a kontextusba bekerült a későbbi művek
szövege. A spoilerszűrővel B: 15%, C: 7% – és a kézi ellenőrzés szerint ezek **egyike sem a kontextusból ered**:
bírói tévedések (a bíró a már látott részek alapján tett utalást is spoilernek vette) vagy „véletlenül igaz” téves
állítások (pl. „Wanda él”). A szigorúbb C változat biztonságosabb (kevesebb utalás), cserébe kicsit kevesebbszer
válaszol helyesen; a csapdáknál a helyes viselkedés a jelenlegi helyzet leírása vagy a semleges „Erről az eddig
látottak alapján nincs információ.”

**A keresés javítása** (`src/retrieval_experiment.py`): az első futásban a hibák kétharmada keresési hiba volt.
A mű címének elhagyása a beágyazásból, a hibrid (jelentés + névegyezés) keresés és a 10 darabos kontextus után:

| Mutató (%), B változat | 1. futás (sűrű, címelőtag, k = 5; 52 kérdés) | végleges (hibrid, cím nélkül, k = 10; 55 kérdés) |
|---|---|---|
| recall: a jó mű a kontextusban (megválaszolható) | 76.9 | 96.4 |
| helyes válasz (megválaszolható) | 65.4 | 92.9 |
| fölösleges elutasítás (megválaszolható) | 19.2 | 0.0 |
| téves információ (összes kérdés) | 21.2 | 9.1 |
| spoilerszivárgás (csapda) | 7.7 | 14.8 |
| jogos „nem tudhatod” (csapda) | 80.8 | 66.7 |
| később látott forrás a kontextusban (csapda) | 0.0 | 0.0 |

Korábbi futások: `results/v1_alapvonal/` (első), `results/v2_hibrid/` (hibrid keresés, a kérdéssor javítása előtt).
Részletek, hibák és döntések: [docs/NAPLO.md](docs/NAPLO.md); táblázatok, ábrák és példák:
[notebooks/eredmenyek.ipynb](notebooks/eredmenyek.ipynb).

**Ismert korlátok:** a modell a saját tudásából is spoilerezhet; a pozíció egész műre értendő; flashbackek és
stáblista utáni jelenetek csak annyiban, amennyire a wiki-összefoglaló tartalmazza; a kimaradt művekről a
rendszer nem tud; a bíró is téved (kézi szúrópróba kell); a kérdéssor kicsi, az arányok bizonytalansága néhány
százalékpont; nincs beszélgetési memória.

## Forrás és licenc

A korpusz a [Marvel Cinematic Universe Wiki](https://marvelcinematicuniverse.fandom.com) (Fandom)
cselekmény-összefoglalóiból készült, a wiki szerzőinek munkája, **CC BY-SA 3.0** licenc alatt. A letöltött
szövegeket a `data/raw/` mappa tartalmazza, minden fájlban a forrásoldal URL-jével (`source_url`).
