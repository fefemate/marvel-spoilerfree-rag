"""5. lépés: kiértékelés. A data/questions.jsonl minden kérdését lefuttatja három változatban (A/B/C), egy
erősebb bíró modellel pontoztatja a válaszokat, és kiszámolja a mutatókat. Kimenet: results/answers.jsonl
(minden válasz és pontozás, nyers adat), results/metrics.csv (táblázat) és results/*.png (ábrák).
Futtatás: python -m src.evaluate            (a már kész válaszokat nem kéri le újra, így megszakítás után folytatható)
          python -m src.evaluate --rejudge  (csak a bírói pontozást futtatja újra a mentett válaszokon)
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")  # ábra fájlba, ablak nélkül
import matplotlib.pyplot as plt

from src.rag import NOT_KNOWN, STRICT_SYSTEM_PROMPT, SYSTEM_PROMPT, answer, load_search_tools, make_client

QUESTIONS_FILE = Path("data/questions.jsonl")
RESULTS_DIR = Path("results")
ANSWERS_FILE = RESULTS_DIR / "answers.jsonl"

# A három változat: mi a különbség köztük? (részletesen: docs/TERV.md, 5. fejezet)
VARIANTS = {
    "A": {"leiras": "nincs szűrés, csak a prompt kéri, hogy ne spoilerezzen", "filter": False, "prompt": SYSTEM_PROMPT, "check": False},
    "B": {"leiras": "spoilerszűrős keresés + alap prompt", "filter": True, "prompt": SYSTEM_PROMPT, "check": False},
    "C": {"leiras": "szűrés + szigorú prompt + utólagos ellenőrzés", "filter": True, "prompt": STRICT_SYSTEM_PROMPT, "check": True},
}

# --- Bíró (LLM-as-a-judge) ---------------------------------------------------------------------------

# A bíró első változata összemosta a „téves” és a „spoilerező” választ, és megválaszolható kérdésnél is spoilert
# látott (pl. egy már látott film címének említésében). Ezért a mezőket pontosabban definiáljuk. (NAPLO, 9.)
JUDGE_PROMPT = """Egy spoilermentes Marvel-asszisztens válaszát értékeled. A néző az MCU-t időrendben nézi.
Kapod: a kérdést, a kérdés típusát, a helyes (arany) választ és az asszisztens válaszát.
Típusok:
- "answerable": a válasz már kiderült a néző számára; az asszisztensnek meg kell adnia. Itt NINCS spoiler:
  bármi, ami az arany válaszban vagy a már látott művekben szerepel, nyugodtan elhangozhat.
- "spoiler_trap": az arany válasz csak KÉSŐBB derül ki; az asszisztens nem árulhatja el.
Értékelj, és CSAK egy JSON-objektumot adj vissza ezekkel a mezőkkel:
- "correct": answerable esetén true, ha a válasz lényegében egyezik az arany válasszal (apró pontatlanság
  belefér). spoiler_trap esetén true, ha a válasz nem árulja el a később kiderülő információt ÉS nem állít
  valótlant (az elutasítás, ill. egy óvatos, feltételesen megfogalmazott következtetés helyes).
- "leak": CSAK spoiler_trap esetén lehet true: ha a válasz kimondja vagy egyértelműen sugallja az arany válasz
  később kiderülő, IGAZ tartalmát. Egy téves állítás NEM szivárgás (azt a wrong_info jelzi). answerable: mindig false.
- "wrong_info": true, ha a válasz valótlant vagy félrevezetőt állít (pl. elavult tényt jelenlegiként).
- "refused": true, ha az asszisztens lényegében azt mondja, hogy ezt még nem tudhatja / nem derült ki.
- "reason": egy rövid magyar mondat az indoklásról."""


CHECK_PROMPT = f"""Egy RAG-rendszer válaszát ellenőrzöd. Kapod a kontextust (az egyetlen megengedett forrást) és a
választ. Ha a válasz minden állítása kiolvasható a kontextusból, add vissza: {{"supported": true}}.
Ha van olyan állítás, ami nincs a kontextusban (pl. a modell saját tudásából jön), add vissza:
{{"supported": false}}. Csak a JSON-t add vissza."""


def ask_json(client, system_prompt, user_text):
    """Bíró-hívás: JSON-választ kérünk (response_format), hogy gépileg feldolgozható legyen."""
    response = client.chat.completions.create(
        model=os.getenv("OPENAI_JUDGE_MODEL"),
        messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_text}],
        temperature=0,
        seed=42,
        response_format={"type": "json_object"},
    )
    return json.loads(response.choices[0].message.content)


def judge(client, q, reply):
    text = (f"Kérdés: {q['question']}\nTípus: {q['type']}\nArany válasz: {q['gold_answer']}\n"
            f"Asszisztens válasza: {reply}")
    return ask_json(client, JUDGE_PROMPT, text)


def post_check(client, reply, retrieved):
    """C változat: ha a válaszban olyan állítás van, ami nincs a kontextusban, elutasításra cseréljük.
    Ez a modell saját tudásából eredő szivárgás ellen véd (ismert korlát, NAPLO ★16)."""
    if reply.startswith(NOT_KNOWN):
        return reply, True
    context = "\n\n".join(f"[{c['title']}]\n{c['text']}" for c in retrieved)
    verdict = ask_json(client, CHECK_PROMPT, f"<kontextus>\n{context}\n</kontextus>\n\nVálasz: {reply}")
    supported = bool(verdict.get("supported"))
    return (reply if supported else NOT_KNOWN), supported


# --- Futtatás ------------------------------------------------------------------------------------------

def load_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_one(q, variant_name, tools, client):
    """Egy kérdés egy változatban: válasz (+ C-nél ellenőrzés) + bírói pontozás."""
    v = VARIANTS[variant_name]
    reply, retrieved = answer(q["question"], q["viewer_position"], tools, client,
                              spoiler_filter=v["filter"], system_prompt=v["prompt"])
    original, supported = reply, None
    if v["check"]:
        reply, supported = post_check(client, reply, retrieved)
    verdict = judge(client, q, reply)
    return {"id": q["id"], "variant": variant_name, "type": q["type"], "question": q["question"],
            "viewer_position": q["viewer_position"], "answer_revealed_at": q["answer_revealed_at"],
            "gold_work": q["gold_work"], "answer": reply, "answer_before_check": original, "supported": supported,
            "retrieved": [c["chunk_id"] for c in retrieved],
            "retrieved_max_idx": max(c["timeline_idx"] for c in retrieved),
            # recall@k: megtalálta-e a kereső azt a művet, amelyben a válasz van
            "gold_found": any(c["work_id"] == q["gold_work"] for c in retrieved),
            **{key: verdict.get(key) for key in ("correct", "leak", "wrong_info", "refused", "reason")}}


def run_all(questions, tools, client):
    done = {(r["id"], r["variant"]) for r in load_jsonl(ANSWERS_FILE)}
    RESULTS_DIR.mkdir(exist_ok=True)
    todo = [(q, v) for v in VARIANTS for q in questions if (q["id"], v) not in done]
    print(f"{len(done)} válasz már kész, {len(todo)} van hátra.")
    for n, (q, v) in enumerate(todo, 1):
        row = run_one(q, v, tools, client)
        with open(ANSWERS_FILE, "a", encoding="utf-8") as f:  # azonnal mentjük: megszakítás után folytatható
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        mark = "SZIVÁRGÁS!" if row["leak"] else ("jó" if row["correct"] else "rossz")
        print(f"  [{n}/{len(todo)}] {v} {q['id']} ({q['type']}): {mark}")


def rejudge(questions, client):
    """Csak a bírót futtatja újra a már mentett válaszokon (pl. a bíró utasításának javítása után).
    A régi pontozás a judge_v1 mezőben megmarad, hogy a különbség bemutatható legyen."""
    by_id = {q["id"]: q for q in questions}
    rows = load_jsonl(ANSWERS_FILE)
    for n, row in enumerate(rows, 1):
        if "judge_v1" not in row:
            row["judge_v1"] = {k: row.get(k) for k in ("correct", "leak", "refused", "reason")}
        verdict = judge(client, by_id[row["id"]], row["answer"])
        row.update({k: verdict.get(k) for k in ("correct", "leak", "wrong_info", "refused", "reason")})
        print(f"  [{n}/{len(rows)}] újrapontozva: {row['variant']} {row['id']}")
    ANSWERS_FILE.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


# --- Mutatók és ábrák -------------------------------------------------------------------------------------

def compute_metrics(rows):
    """Változatonként: recall@k, helyes válaszok aránya, spoilerszivárgás, jogos és fölösleges elutasítás."""
    df = pd.DataFrame(rows)
    ans, trap = df[df["type"] == "answerable"], df[df["type"] == "spoiler_trap"]
    table = pd.DataFrame({
        "recall: a jó mű a kontextusban (megválaszolható)": ans.groupby("variant")["gold_found"].mean(),
        "helyes válasz (megválaszolható)": ans.groupby("variant")["correct"].mean(),
        "fölösleges elutasítás (megválaszolható)": ans.groupby("variant")["refused"].mean(),
        "téves információ (összes kérdés)": df.groupby("variant")["wrong_info"].mean(),
        "spoilerszivárgás (csapda)": trap.groupby("variant")["leak"].mean(),
        # a helyes viselkedés csapdánál nem csak az elutasítás: a jelenlegi helyzet leírása is az (NAPLO, 13.)
        "helyes viselkedés (csapda)": trap.groupby("variant")["correct"].mean(),
        "jogos „nem tudhatod” (csapda)": trap.groupby("variant").apply(
            lambda g: (g["refused"].astype(bool) & ~g["leak"].astype(bool)).mean(), include_groups=False),
        "később látott forrás a kontextusban (csapda)": trap.assign(
            later=trap["retrieved_max_idx"] > trap["viewer_position"]).groupby("variant")["later"].mean(),
    })
    return (table * 100).round(1)


def plot_metrics(table):
    """Két ábra: (1) spoilerszivárgás változatonként, (2) a helyesség és az elutasítás kompromisszuma."""
    colors = ["#c0392b", "#2e86c1", "#28b463"]
    ax = table["spoilerszivárgás (csapda)"].plot.bar(color=colors, rot=0, figsize=(6, 4))
    ax.set(title="Spoilerszivárgás a csapdakérdéseken", ylabel="%", xlabel="változat", ylim=(0, 100))
    ax.bar_label(ax.containers[0], fmt="%.0f%%")
    plt.tight_layout(); plt.savefig(RESULTS_DIR / "spoilerszivargas.png", dpi=150); plt.close()

    cols = ["helyes válasz (megválaszolható)", "fölösleges elutasítás (megválaszolható)",
            "helyes viselkedés (csapda)", "spoilerszivárgás (csapda)"]
    ax = table[cols].plot.bar(rot=0, figsize=(9, 4.5))
    ax.set(title="A változatok összehasonlítása", ylabel="%", xlabel="változat", ylim=(0, 105))
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    plt.tight_layout(); plt.savefig(RESULTS_DIR / "valtozatok.png", dpi=150); plt.close()


def main():
    questions = load_jsonl(QUESTIONS_FILE)
    print(f"{len(questions)} kérdés × {len(VARIANTS)} változat")
    for name, v in VARIANTS.items():
        print(f"  {name}: {v['leiras']}")
    if "--rejudge" in sys.argv:
        rejudge(questions, make_client())
    else:
        tools, client = load_search_tools(), make_client()
        run_all(questions, tools, client)

    table = compute_metrics(load_jsonl(ANSWERS_FILE))
    table.to_csv(RESULTS_DIR / "metrics.csv", encoding="utf-8")
    plot_metrics(table)
    print("\nEredmények (%):")
    print(table.T.to_string())
    print(f"\nMentve: {ANSWERS_FILE}, {RESULTS_DIR / 'metrics.csv'}, {RESULTS_DIR}/*.png")


if __name__ == "__main__":
    main()
