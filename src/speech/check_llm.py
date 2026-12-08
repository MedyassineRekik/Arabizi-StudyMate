"""Check that the LLM API key works and that the configured model is available.

Usage (from project root):
    python -m src.speech.check_llm
"""
import os
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
BASE_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
}
KEY_NAMES = {"groq": "GROQ_API_KEY", "openrouter": "OPENROUTER_API_KEY"}


def main() -> None:
    load_dotenv(ROOT / ".env")
    provider = os.getenv("LLM_PROVIDER", "groq").strip().lower()
    model = os.getenv("LLM_MODEL", "openai/gpt-oss-120b").strip()

    if provider not in BASE_URLS:
        print(f"LLM_PROVIDER inconnu: '{provider}' (attendu: groq ou openrouter)")
        return

    api_key = os.getenv(KEY_NAMES[provider], "").strip()
    if not api_key:
        print(f"{KEY_NAMES[provider]} est vide dans .env")
        return

    print(f"Provider: {provider} | Modele: {model} | Cle: {api_key[:4]}... ({len(api_key)} caracteres)")
    headers = {"Authorization": f"Bearer {api_key}"}
    base_url = BASE_URLS[provider]

    # 1) Liste des modeles disponibles
    try:
        response = requests.get(f"{base_url}/models", headers=headers, timeout=30)
    except requests.RequestException as error:
        print(f"Erreur reseau: {error}")
        return

    if response.status_code == 401:
        print("Cle refusee (401): verifie la cle dans .env")
        return
    if response.status_code != 200:
        print(f"Erreur {response.status_code}: {response.text[:300]}")
        return

    available = sorted(item["id"] for item in response.json().get("data", []))
    print(f"{len(available)} modeles disponibles.")
    gpt_oss = [name for name in available if "gpt-oss" in name]
    print("Modeles gpt-oss trouves:", gpt_oss if gpt_oss else "aucun")

    if model not in available:
        print(f"\nLe modele '{model}' n'est PAS dans la liste.")
        print("Corrige LLM_MODEL dans .env avec un nom exact de la liste ci-dessus.")
        return
    print(f"Le modele '{model}' est disponible.")

    # 2) Petit appel de test
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Reponds seulement par le mot: ok"}],
        "max_tokens": 500,
        "temperature": 0,
    }
    response = requests.post(f"{base_url}/chat/completions", headers=headers, json=payload, timeout=60)
    if response.status_code != 200:
        print(f"Erreur {response.status_code} sur l'appel de test: {response.text[:300]}")
        return

    answer = response.json()["choices"][0]["message"].get("content") or "(reponse vide)"
    print(f"Reponse du modele: {answer.strip()}")
    print("\nOK: l'API LLM est prete.")


if __name__ == "__main__":
    main()