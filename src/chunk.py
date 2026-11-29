"""2. lépés: darabolás. A data/raw/ összefoglalóit kb. 300–500 szavas darabokra vágja (mindig
bekezdéshatáron), és minden darabra ráírja, melyik műből jön, hányadik az időrendben, és hányadik
darab a művön belül. Az eredmény a data/chunks.jsonl (soronként egy darab), erre épül az index.
Futtatás: python -m src.chunk
"""
import json
import re
from pathlib import Path

RAW_DIR = Path("data/raw")
CHUNKS_FILE = Path("data/chunks.jsonl")
TARGET_WORDS = 300  # ha egy darab elérte ezt, lezárjuk a bekezdés végén
MAX_WORDS = 500     # ennél hosszabb darabot nem engedünk (a következő bekezdés már új darabba megy)
MIN_WORDS = 100     # az ennél rövidebb maradékot a mű végén az előző darabhoz csapjuk


def word_count(text):
    return len(text.split())


def split_into_paragraphs(text):
    """A szöveget bekezdésekre bontja (üres sorok mentén)."""
    return [p.strip() for p in re.split(r"\n+", text) if p.strip()]


def group_paragraphs(paragraphs):
    """A bekezdéseket egymás után darabokba gyűjti. Bekezdést soha nem vágunk ketté, így egy darab
    mindig összefüggő, érthető szöveg. (A letöltött szövegekben nincs 300 szónál hosszabb bekezdés.)"""
    chunks, current = [], []
    for paragraph in paragraphs:
        too_long = word_count(" ".join(current + [paragraph])) > MAX_WORDS
        if current and too_long:
            chunks.append(current)
            current = []
        current.append(paragraph)
        if word_count(" ".join(current)) >= TARGET_WORDS:
            chunks.append(current)
            current = []
    if current:
        # egy túl rövid utolsó darab rosszul kereshető, ezért inkább az előzőhöz tesszük
        if chunks and word_count(" ".join(current)) < MIN_WORDS:
            chunks[-1].extend(current)
        else:
            chunks.append(current)
    return ["\n\n".join(chunk) for chunk in chunks]


def chunk_work(work):
    """Egy mű összes darabja, metaadatokkal. A 'part' / 'parts' mező csak tájékoztató (a darab sorrendje
    a művön belül); szűrésre NEM használjuk, mert a néző pozíciója mindig egész műre vonatkozik."""
    pieces = group_paragraphs(split_into_paragraphs(work["text"]))
    return [{
        "chunk_id": f"{work['id']}#{i}",
        "work_id": work["id"],
        "title": work["title"],
        "type": work["type"],
        "timeline_idx": work["timeline_idx"],
        "release_idx": work["release_idx"],
        "part": i,
        "parts": len(pieces),
        "source_url": work["source_url"],
        "word_count": word_count(text),
        "text": text,
    } for i, text in enumerate(pieces, start=1)]


def main():
    works = [json.loads(p.read_text(encoding="utf-8")) for p in RAW_DIR.glob("*.json")]
    works.sort(key=lambda w: w["timeline_idx"])
    all_chunks = []
    for work in works:
        all_chunks.extend(chunk_work(work))
    with open(CHUNKS_FILE, "w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    sizes = sorted(c["word_count"] for c in all_chunks)
    print(f"{len(works)} műből {len(all_chunks)} darab készült -> {CHUNKS_FILE}")
    print(f"Darabméret (szó): legkisebb {sizes[0]}, medián {sizes[len(sizes) // 2]}, legnagyobb {sizes[-1]}")
    print(f"Darab/mű: legkevesebb {min(c['parts'] for c in all_chunks)}, legtöbb {max(c['parts'] for c in all_chunks)}")


if __name__ == "__main__":
    main()
