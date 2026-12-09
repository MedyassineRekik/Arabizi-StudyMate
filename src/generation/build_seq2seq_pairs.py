import argparse
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

RAW = Path("data/raw/master_dataset.jsonl")
KB_DIR = Path("data/knowledge_base/academic")
OUT = Path("data/seq2seq/pairs_raw.jsonl")
MODEL = "openai/gpt-oss-120b"

SYSTEM = (
    "Tu écris des conseils pour étudiants tunisiens en arabizi tunisien "
    "(lettres latines + chiffres: 3, 7, 9, 5). Réponds en 2 phrases courtes "
    "(25 à 35 mots), TOUJOURS en arabizi, jamais en français ni en anglais "
    "complet (quelques mots comme revision, examen, pause sont permis). "
    "Appuie-toi UNIQUEMENT sur le document fourni et réponds à la question "
    "de l'étudiant. Pas de félicitations, pas de liste, pas de markdown, "
    "pas d'emoji, pas de verset. Si l'émotion est stressed ou sad, commence "
    "par une courte phrase de soutien.\n\n"
    "Exemples de style:\n"
    "1) Message: kifech najm n7assen tari9ti fel revision? (active recall)\n"
    "Réponse: Jarreb active recall: ba3d ma ta9ra partie, sakker el cours w "
    "7awel tjaweb 3la as2la men rasek. Hedhi a7sen men ma te9ra el cours marra o5ra.\n"
    "2) Message: 5ayef mel examen (stressed, pause et respiration)\n"
    "Réponse: Normal t7ess b stress 9bal el examen, mouch wa7dek fiha. "
    "Khoudh pause sghira, tnaffes bchwaya w ba3d erja3 lel revision b rou7 ahda.\n"
    "3) Message: 3andi barcha revision w ma na3refch kifech nbda (priorisation)\n"
    "Réponse: Mouch mouchkil, ibda bel matière elli examen mte3ha el a9reb. "
    "Okteb liste sghira b 3 tâches lyoum w kammal wa7da wa7da."
)


def load_docs() -> dict:
    docs = {}
    for path in KB_DIR.glob("*.jsonl"):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = {k.lower(): v for k, v in json.loads(line).items()}
                    docs.setdefault(d["category"], []).append(d)
    return docs


def pick_doc(docs: dict, msg: str, intent: str, emotion: str) -> dict:
    pool = docs.get(intent, [])
    ok = [d for d in pool if emotion in d.get("compatible_emotions", [emotion])] or pool
    texts = [f"{d['title']} {' '.join(d.get('keywords', []))} {d['content']}" for d in ok]
    vec = TfidfVectorizer().fit(texts + [msg])
    sims = cosine_similarity(vec.transform([msg]), vec.transform(texts))[0]
    return ok[int(sims.argmax())]


def generate(client: Groq, msg: str, intent: str, emotion: str, doc: dict) -> str:
    user = (
        f"Message étudiant: {msg}\nIntent: {intent}\nÉmotion: {emotion}\n"
        f"Document ({doc['title']}): {doc['content']}"
    )
    for _ in range(3):
        try:
            r = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "system", "content": SYSTEM},
                          {"role": "user", "content": user}],
                temperature=0.5,
                max_tokens=800,
                reasoning_effort="low",
            )
            return (r.choices[0].message.content or "").strip()
        except Exception as e:
            print("  retry:", e)
            time.sleep(3)
    return ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise SystemExit("GROQ_API_KEY manquante dans .env")
    client = Groq(api_key=key)
    docs = load_docs()

    with open(RAW, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    if args.limit:
        rows = rows[: args.limit]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if OUT.exists():
        with open(OUT, encoding="utf-8") as f:
            done = {json.loads(l)["id"] for l in f if l.strip()}

    with open(OUT, "a", encoding="utf-8") as out:
        for i, r in enumerate(rows, 1):
            if r["id"] in done:
                continue
            doc = pick_doc(docs, r["text"], r["intent"], r["emotion"])
            target = generate(client, r["text"], r["intent"], r["emotion"], doc)
            if not target:
                continue
            src = f"[{r['intent']}] [{r['emotion']}] {r['text']} || {doc['title']}"
            out.write(json.dumps({
                "id": r["id"], "doc_id": doc["doc_id"], "input": src,
                "target": target, "source": "synthetic_llm", "validated": False,
            }, ensure_ascii=False) + "\n")
            out.flush()
            print(f"[{i}/{len(rows)}] {r['id']}")
            time.sleep(0.4)


if __name__ == "__main__":
    main()