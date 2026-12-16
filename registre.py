# registre.py
"""
Le registre de modèles en ligne de commande.

  make registre            # les versions, leurs alias et leurs scores sur le test
  make promouvoir V=2      # la version 2 devient le champion (celle qu'on sert)
"""
import sys

from src.config import settings
from src.registre import lister, promouvoir


def _pct(x: str, signe: bool = False) -> str:
    try:
        v = float(x) * 100
    except ValueError:
        return x
    return f"{v:+.0f} pts" if signe else f"{v:.0f} %"


def afficher() -> None:
    versions = lister()
    if not versions:
        print(f"Aucune version de « {settings.registry_model_name} » pour l'instant.\n"
              "Une version apparaît quand  make juger  donne PASS.")
        return
    print(f"Registre : {settings.registry_model_name}\n")
    print(f"{'version':>8}  {'alias':<22} {'run':<16} {'test intent':>11} "
          f"{'test exact':>10} {'avance/prompt':>13}")
    for v in versions:
        alias = ", ".join(v["alias"]) or "-"
        print(f"{v['version']:>8}  {alias:<22} {v['run']:<16} "
              f"{_pct(v['test_intent_acc']):>11} {_pct(v['test_exact']):>10} "
              f"{_pct(v['avance_sur_prompt'], signe=True):>13}")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "promouvoir":
        version = int(sys.argv[2])
        ancien = promouvoir(version)
        print(f"✅ La version {version} est maintenant le champion.")
        if ancien and ancien != version:
            print(f"   (ancien champion : version {ancien}. Pour revenir en arrière :"
                  f"  make promouvoir V={ancien})")
        print("   Un service déjà lancé garde l'ancienne version : relance  make servir\n")
    afficher()
