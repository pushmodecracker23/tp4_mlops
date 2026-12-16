# juger.py
"""
JUGER, en pipeline Prefect : choisir le run sur la validation -> récupérer son
adaptateur -> lire le prompt -> porte de qualité sur le TEST SCELLÉ ->
enregistrer le verdict -> proposer au registre (challenger) si la porte passe.

Les étapes sont dans src/flows.py (flow « Juger »).

  make juger                        # juge le meilleur run selon la VALIDATION
  uv run python juger.py <run_id>   # juge un run précis
"""
import sys

from src.flows import juger, lancer

if __name__ == "__main__":
    lancer(juger, sys.argv[1] if len(sys.argv) > 1 else None)
