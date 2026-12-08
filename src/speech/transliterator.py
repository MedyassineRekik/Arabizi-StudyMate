"""Convert Arabic-script Tunisian text into Tunisian Arabizi.

Primary method: LLM API (Groq / OpenRouter).
Fallback method: dictionary + letter rules (lower quality, works offline).

Usage (from project root):
    python -m src.speech.transliterator                 # run the 9-sample experiment
    python -m src.speech.transliterator "عندي برشة ريفيزيون"   # test one sentence
"""
import json
import os
import re
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
WHISPER_REPORT = ROOT / "reports" / "whisper_experiment.json"
OUTPUT_REPORT = ROOT / "reports" / "transliteration_experiment.json"
BASE_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
}
KEY_NAMES = {"groq": "GROQ_API_KEY", "openrouter": "OPENROUTER_API_KEY"}

SYSTEM_PROMPT = """You convert Tunisian Arabic written in Arabic script into Tunisian Arabizi (Latin letters and digits).

Context: the text comes from speech recognition of a Tunisian student talking to a study assistant. It may contain recognition errors, so use the context (studying, revision, planning, motivation, exam stress) to infer the word the student really said.

Arabizi conventions: ع=3, ح=7, ق=9, خ=5 (or kh), غ=gh, ش=ch, ث=th, ذ=dh.
French loanwords (revision, examen, planning, stress, motivation, cours) keep their Latin spelling.

Rules:
- Answer with ONE line: the Arabizi sentence only.
- Lowercase, no punctuation, no explanation, no Arabic script.

Examples:
Arabic: كيفاش نراجع
Arabizi: kifech nraje3
Arabic: نحب نبدا نقرا
Arabizi: n7eb nebda na9ra
Arabic: عندي امتحان غدوة
Arabizi: 3andi examen ghodwa
Arabic: ما نجمش نركز
Arabizi: ma nejmch nrakez"""


class TransliterationError(Exception):
    """Raised when the LLM transliteration cannot be obtained."""


# ----------------------------------------------------------------------
# Fallback: dictionary + letter rules
# ----------------------------------------------------------------------
COMMON_WORDS = {
    "عندي": "3andi", "برشة": "barcha", "برشا": "barcha", "نحب": "n7eb",
    "نبدأ": "nebda", "نبدا": "nebda", "نقرا": "na9ra", "نقرأ": "na9ra",
    "كيفاش": "kifech", "بش": "bech", "شنوة": "chnowa", "شنو": "chnowa",
    "نعمل": "na3mel", "ياسر": "yeser", "يسر": "yeser", "فرحان": "far7an",
    "خايف": "5ayef", "خايفة": "5ayef", "امتحان": "examen", "غدوة": "ghodwa",
    "ريفيزيون": "revision", "ريويزيون": "revision", "بلانيك": "planning",
    "موتيباسيون": "motivation", "ستريسي": "stressé", "طريقة": "tari9a",
    "نتعلم": "net3alem", "مش": "mech", "منيش": "manich", "عارف": "3aref",
    "على": "3la", "في": "fi", "و": "w", "ما": "ma", "من": "men",
}

LETTER_MAP = {
    "ا": "a", "أ": "a", "إ": "i", "آ": "a", "ء": "", "ئ": "i", "ؤ": "ou",
    "ب": "b", "ت": "t", "ث": "th", "ج": "j", "ح": "7", "خ": "kh",
    "د": "d", "ذ": "dh", "ر": "r", "ز": "z", "س": "s", "ش": "ch",
    "ص": "s", "ض": "d", "ط": "t", "ظ": "dh", "ع": "3", "غ": "gh",
    "ف": "f", "ق": "9", "ك": "k", "ل": "l", "م": "m", "ن": "n",
    "ه": "h", "و": "ou", "ي": "i", "ى": "a", "ة": "a",
}
DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u0640]")


def rule_based_transliterate(arabic_text: str) -> str:
    """Offline transliteration: dictionary first, then letter-by-letter."""
    text = DIACRITICS.sub("", arabic_text or "")
    text = re.sub(r"[^\w\s]", " ", text)
    words = []
    for word in text.split():
        if word in COMMON_WORDS:
            words.append(COMMON_WORDS[word])
        else:
            words.append("".join(LETTER_MAP.get(char, char) for char in word).lower())
    return re.sub(r"\s+", " ", " ".join(words)).strip()


# ----------------------------------------------------------------------
# Primary: LLM API
# ----------------------------------------------------------------------
def _config() -> tuple[str, str, str]:
    load_dotenv(ROOT / ".env")
    provider = os.getenv("LLM_PROVIDER", "groq").strip().lower()
    if provider not in BASE_URLS:
        raise TransliterationError(f"LLM_PROVIDER inconnu: {provider}")
    api_key = os.getenv(KEY_NAMES[provider], "").strip()
    if not api_key:
        raise TransliterationError(f"{KEY_NAMES[provider]} est vide dans .env")
    model = os.getenv("LLM_MODEL", "openai/gpt-oss-120b").strip()
    return BASE_URLS[provider], api_key, model


def _clean(answer: str) -> str:
    line = answer.strip().splitlines()[0] if answer.strip() else ""
    line = re.sub(r"^arabizi\s*:\s*", "", line, flags=re.IGNORECASE)
    line = re.sub(r"[^\w\s]", " ", line.lower())
    return re.sub(r"\s+", " ", line).strip()


def transliterate(arabic_text: str) -> str:
    """LLM transliteration. Raises TransliterationError on any API failure."""
    if not arabic_text or not arabic_text.strip():
        return ""
    base_url, api_key, model = _config()
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Arabic: {arabic_text.strip()}\nArabizi:"},
        ],
        "temperature": 0,
        "max_tokens": 1000,
        "reasoning_effort": "low",
    }
    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        response = requests.post(f"{base_url}/chat/completions", headers=headers, json=payload, timeout=60)
        if response.status_code == 400 and "reasoning_effort" in response.text:
            payload.pop("reasoning_effort")
            response = requests.post(f"{base_url}/chat/completions", headers=headers, json=payload, timeout=60)
    except requests.RequestException as error:
        raise TransliterationError(f"Erreur reseau: {error}") from error
    if response.status_code != 200:
        raise TransliterationError(f"Erreur API {response.status_code}: {response.text[:200]}")
    try:
        content = response.json()["choices"][0]["message"].get("content") or ""
    except (KeyError, IndexError, ValueError) as error:
        raise TransliterationError(f"Reponse API inattendue: {error}") from error
    result = _clean(content)
    if not result:
        raise TransliterationError("Reponse vide du LLM")
    return result


def transliterate_with_fallback(arabic_text: str) -> tuple[str, str]:
    """Return (arabizi_text, method) where method is 'llm' or 'rules'."""
    try:
        return transliterate(arabic_text), "llm"
    except TransliterationError:
        return rule_based_transliterate(arabic_text), "rules"


# ----------------------------------------------------------------------
# Experiment on the recorded samples
# ----------------------------------------------------------------------
def _tokens(text: str) -> set[str]:
    return set(re.sub(r"[^\w\s]", " ", text.lower()).split())


def run_experiment() -> None:
    if not WHISPER_REPORT.exists():
        print(f"Fichier introuvable: {WHISPER_REPORT}")
        return
    data = json.loads(WHISPER_REPORT.read_text(encoding="utf-8"))

    rows, exact, recall_sum = [], 0, 0.0
    for item in data:
        arabic = item["outputs"]["A_ar_no_prompt"]["text"]
        reference = item["reference"]
        try:
            prediction = transliterate(arabic)
        except TransliterationError as error:
            print(f"{item['file']}: {error}")
            continue
        ref_tokens = _tokens(reference)
        recall = len(ref_tokens & _tokens(prediction)) / len(ref_tokens) if ref_tokens else 0.0
        is_exact = _tokens(prediction) == ref_tokens and bool(ref_tokens)
        exact += is_exact
        recall_sum += recall
        rows.append({"file": item["file"], "whisper": arabic, "reference": reference,
                     "llm": prediction, "word_recall": round(recall, 2), "exact": is_exact})
        print("=" * 60)
        print(f"{item['file']}\n  whisper  : {arabic}\n  reference: {reference}\n  llm      : {prediction}")
        print(f"  mots de la reference retrouves: {recall:.0%}")

    if rows:
        print("=" * 60)
        print(f"Phrases exactes: {exact}/{len(rows)} | rappel moyen des mots: {recall_sum / len(rows):.0%}")
        OUTPUT_REPORT.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Resultats sauvegardes dans {OUTPUT_REPORT}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) > 1:
        sentence = " ".join(sys.argv[1:])
        print("Arabe  :", sentence)
        print("Regles :", rule_based_transliterate(sentence))
        text, method = transliterate_with_fallback(sentence)
        print(f"Final  : {text}  (methode: {method})")
    else:
        run_experiment()