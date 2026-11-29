"""1. lépés: letöltés. A config/timeline.yaml minden művéhez letölti az MCU Wikiről a
cselekmény-összefoglalót („Plot” szakasz, ha nincs: „Synopsis”), megtisztítja a wiki-jelölésektől,
és művenként egy JSON-fájlba menti a data/raw/ mappába. A már letöltött műveket nem tölti le újra.
Futtatás: python -m src.scrape            (újraletöltés mindenből: python -m src.scrape --force)
"""
import json
import re
import sys
import time
from datetime import date
from pathlib import Path

import requests
import yaml

API_URL = "https://marvelcinematicuniverse.fandom.com/api.php"
WIKI_URL = "https://marvelcinematicuniverse.fandom.com/wiki/"
# Saját, beszédes User-Agent: a wiki üzemeltetői így látják, ki és miért kérdez.
HEADERS = {"User-Agent": "marvel-spoilerfree-rag/0.1 (university course project; MediaWiki API)"}
DELAY_SECONDS = 1.0  # udvariassági szünet két kérés között, hogy ne terheljük a wikit

TIMELINE_FILE = Path("config/timeline.yaml")
RAW_DIR = Path("data/raw")


def load_works():
    """Beolvassa a művek listáját az idővonal-fájlból."""
    with open(TIMELINE_FILE, encoding="utf-8") as f:
        return yaml.safe_load(f)["works"]


def fetch_wikitext(page_title):
    """Letölti egy wiki-oldal nyers forrásszövegét (wikitext). Hiba esetén néhányszor újrapróbálja."""
    params = {"action": "parse", "page": page_title, "prop": "wikitext",
              "redirects": 1, "format": "json", "formatversion": 2}
    for attempt in range(1, 4):
        try:
            response = requests.get(API_URL, params=params, headers=HEADERS, timeout=30)
            response.raise_for_status()
            return response.json()["parse"]["wikitext"]
        except (requests.RequestException, KeyError) as error:
            print(f"   hiba ({attempt}. próba): {error}")
            time.sleep(5 * attempt)
    raise RuntimeError(f"Nem sikerült letölteni: {page_title}")


def extract_section(wikitext, section_name):
    """Kivág egy fő szakaszt (pl. ==Plot==) a következő fő szakaszig, az alszakaszokkal együtt.
    A szóközöket a fejlécben megengedjük, mert a wikin előfordul pl. '==Plot =='."""
    pattern = rf"^==\s*{section_name}\s*==\s*$(.*?)(?=^==[^=]|\Z)"
    match = re.search(pattern, wikitext, flags=re.MULTILINE | re.DOTALL)
    return match.group(1).strip() if match else ""


def clean_wikitext(text):
    """A wiki-jelölésekből sima szöveget csinál."""
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)              # rejtett megjegyzések
    text = re.sub(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>", "", text, flags=re.DOTALL)  # lábjegyzetek
    while re.search(r"\{\{[^{}]*\}\}", text):                            # sablonok (egymásba ágyazva is)
        text = re.sub(r"\{\{[^{}]*\}\}", "", text)
    text = re.sub(r"\[\[(?:File|Image):[^\[\]]*(?:\[\[[^\]]*\]\][^\[\]]*)*\]\]", "", text)  # képek
    text = re.sub(r"\[\[[^\]|]*\|([^\]]*)\]\]", r"\1", text)             # [[Oldal|szöveg]] -> szöveg
    text = re.sub(r"\[\[([^\]]*)\]\]", r"\1", text)                      # [[Oldal]] -> Oldal
    text = re.sub(r"'{2,}", "", text)                                    # dőlt/félkövér jelölés
    text = re.sub(r"^=+\s*(.*?)\s*=+\s*$", r"\1", text, flags=re.MULTILINE)  # alcímek -> sima sor
    text = re.sub(r"<[^>]+>", "", text)                                  # maradék HTML-címkék
    text = re.sub(r"\n{3,}", "\n\n", text)                               # sok üres sor -> egy
    return text.strip()


def scrape_work(work):
    """Egy mű letöltése és feldolgozása; visszaadja a mentendő adatot."""
    wikitext = fetch_wikitext(work["wiki_page"])
    section = "Plot"
    raw_section = extract_section(wikitext, "Plot")
    if len(raw_section.split()) < 50:  # ha a „Plot” üres vagy csak „To be added”, a rövid összefoglaló jön
        section = "Synopsis"
        raw_section = extract_section(wikitext, "Synopsis")
    text = clean_wikitext(raw_section)
    return {
        **work,  # az idővonal adatai (id, cím, timeline_idx, release_idx, ...) a darabolásnak kellenek
        "source_url": WIKI_URL + work["wiki_page"].replace(" ", "_"),
        "section": section,
        "fetched_at": date.today().isoformat(),
        "word_count": len(text.split()),
        "text": text,
        "raw_wikitext": raw_section,  # a nyers változatot is megtartjuk, ha a tisztítást később javítani kell
    }


def main(force=False):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    works = load_works()
    print(f"{len(works)} mű az idővonalon. Letöltés ide: {RAW_DIR}/")
    downloaded, skipped = 0, 0
    for work in works:
        out_file = RAW_DIR / f"{work['id']}.json"
        if out_file.exists() and not force:
            skipped += 1
            continue
        data = scrape_work(work)
        out_file.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        downloaded += 1
        warning = "  <-- FIGYELEM: rövid!" if data["word_count"] < 150 else ""
        print(f"[{work['timeline_idx']:>2}] {work['title']}: {data['word_count']} szó ({data['section']}){warning}")
        time.sleep(DELAY_SECONDS)
    total_words = sum(json.loads(p.read_text(encoding="utf-8"))["word_count"] for p in RAW_DIR.glob("*.json"))
    print(f"Kész: {downloaded} letöltve, {skipped} már megvolt (cache). Összesen {total_words} szó.")


if __name__ == "__main__":
    main(force="--force" in sys.argv)
