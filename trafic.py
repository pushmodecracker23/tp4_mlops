# trafic.py
"""
Simuler des UTILISATEURS : envoyer des demandes au service, une par une.

  make trafic            # trafic normal (trafic/normal.txt), servi par le LoRA
  make trafic-prompt     # le même trafic, servi par le modèle de base + prompt
  make trafic-derive     # trafic qui dérive (trafic/derive.txt)

Options : --jeu normal|derive  --mode lora|prompt  --tours N (repasser N fois)
"""
import argparse
import json
import random
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

from src.config import settings


def lire_phrases(jeu: str) -> list[str]:
    lignes = Path(f"trafic/{jeu}.txt").read_text(encoding="utf-8").splitlines()
    return [x.strip() for x in lignes if x.strip() and not x.startswith("#")]


def envoyer(phrase: str, mode: str) -> dict:
    corps = json.dumps({"phrase": phrase, "mode": mode}).encode("utf-8")
    req = urllib.request.Request(f"{settings.service_url}/predire", data=corps,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--jeu", default="normal", choices=["normal", "derive"])
    p.add_argument("--mode", default="lora", choices=["lora", "prompt"])
    p.add_argument("--tours", type=int, default=1)
    args = p.parse_args()

    phrases = lire_phrases(args.jeu) * args.tours
    random.Random(0).shuffle(phrases)
    print(f"Trafic « {args.jeu} », mode {args.mode} : {len(phrases)} demandes "
          f"vers {settings.service_url}\n")
    intentions, latences, kv = Counter(), [], []
    for i, phrase in enumerate(phrases, 1):
        try:
            r = envoyer(phrase, args.mode)
        except urllib.error.URLError as exc:
            sys.exit(f"❌ Service injoignable ({exc.reason}). Lance-le d'abord :  make servir")
        intentions[r["intention"]] += 1
        latences.append(r["latence_s"])
        kv.append(r["kv_cache_mo"])
        print(f"{i:>3}. {phrase[:55]:<55} -> {r['intention']:<16} "
              f"{r['latence_s']:>5.2f} s  KV {r['kv_cache_mo']:>5.1f} Mo")
        time.sleep(0.2)

    print(f"\nLatence moyenne : {sum(latences)/len(latences):.2f} s   "
          f"KV cache moyen : {sum(kv)/len(kv):.1f} Mo")
    print("Intentions prédites : " + ", ".join(f"{k} {v}" for k, v in intentions.most_common()))


if __name__ == "__main__":
    main()
