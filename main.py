# main.py
"""
RÉGLER, en pipeline Prefect : garde-fou des jeux -> importer le modèle ->
entraîner -> mesurer sur la VALIDATION -> enregistrer dans MLflow.
Comme au TP3, ce programme ne lit JAMAIS le test.

Les étapes sont dans src/flows.py (flow « Régler »).

Pré-requis : `make setup`.
Lancer :  make run   (puis regarde http://localhost:4200)
"""
from src.flows import lancer, regler

if __name__ == "__main__":
    lancer(regler)
