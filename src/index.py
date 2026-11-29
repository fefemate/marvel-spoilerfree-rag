"""3. lépés: indexelés. A data/chunks.jsonl minden darabját a többnyelvű beágyazó modellel (bge-m3)
számsorrá (vektorrá) alakítja, és egy FAISS-indexbe teszi. Ezen az indexen keres majd a rag.py.
Az első futás letölti a modellt (~2,2 GB, egyszer), utána a gépen marad.
Futtatás: python -m src.index
"""
import json
import time
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL = "BAAI/bge-m3"  # többnyelvű: a magyar kérdés és az angol szöveg „közös térbe” kerül
CHUNKS_FILE = Path("data/chunks.jsonl")
INDEX_DIR = Path("data/index")
INDEX_FILE = INDEX_DIR / "chunks.faiss"
IDS_FILE = INDEX_DIR / "chunk_ids.json"  # az index i-edik sora melyik darab – ezzel ellenőrizzük az összetartozást


def load_chunks():
    with open(CHUNKS_FILE, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_model():
    model = SentenceTransformer(EMBEDDING_MODEL)
    model.max_seq_length = 1024  # a darabok max. ~700 token hosszúak, ennél hosszabbra nincs szükség
    return model


def text_for_embedding(chunk):
    """Csak a darab szövegét ágyazzuk be. Eredetileg a mű címét is elé írtuk, de ez torzított: a „Captain
    America” / „Thor” című filmek darabjai minden ilyen nevű kérdésnél előre kerültek, akkor is, ha a válasz egy
    másik műben volt (NAPLO ★8, ★14). A kísérlet (src/retrieval_experiment.py) szerint cím nélkül jobb a recall@k."""
    return chunk["text"]


def embed(model, texts):
    """Szövegek -> vektorok. A normalizálás miatt a vektorok szorzata a koszinusz-hasonlóság lesz."""
    vectors = model.encode(texts, batch_size=8, normalize_embeddings=True, show_progress_bar=True)
    return np.asarray(vectors, dtype="float32")


def build_index(vectors):
    """Egyszerű, pontos FAISS-index (minden darabot összevet a kérdéssel). 222 darabnál ez villámgyors,
    nincs szükség közelítő, bonyolultabb indexre."""
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def main():
    chunks = load_chunks()
    print(f"{len(chunks)} darab beolvasva. Modell betöltése: {EMBEDDING_MODEL} (első alkalommal letöltés)...")
    model = load_model()
    start = time.time()
    vectors = embed(model, [text_for_embedding(c) for c in chunks])
    print(f"Beágyazás kész: {vectors.shape[0]} vektor, egyenként {vectors.shape[1]} szám, {time.time() - start:.0f} mp alatt")
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(build_index(vectors), str(INDEX_FILE))
    IDS_FILE.write_text(json.dumps([c["chunk_id"] for c in chunks]), encoding="utf-8")
    print(f"Index elmentve: {INDEX_FILE}")


if __name__ == "__main__":
    main()
