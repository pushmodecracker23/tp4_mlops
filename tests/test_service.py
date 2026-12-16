# tests/test_service.py  —  lancer avec :  make test
# Les mesures de dérive du service, testées sans modèle ni serveur.
from types import SimpleNamespace

import torch

from src.service import mots, part_inconnus, reference, taille_kv_cache


def test_mots_en_minuscules_et_sans_ponctuation():
    assert mots("Supprime l'alarme, STP !") == ["supprime", "l", "alarme", "stp"]


def test_part_de_mots_inconnus():
    vocab = {"mets", "une", "alarme"}
    assert part_inconnus("mets une alarme", vocab) == 0.0
    assert part_inconnus("commande une pizza", vocab) == 2 / 3
    assert part_inconnus("", vocab) == 0.0


def test_reference_tiree_des_donnees():
    ref = reference()
    assert 3 < ref["longueur_mots"] < 10          # des phrases courtes
    assert 0 < ref["mots_inconnus"] < 0.5         # la validation reste dans le domaine
    assert "alarme" in ref["vocabulaire"]


def test_taille_du_kv_cache():
    # 2 couches, clés et valeurs de forme (1 lot, 8 têtes, 10 tokens, 128) en float32
    couche = SimpleNamespace(keys=torch.zeros(1, 8, 10, 128), values=torch.zeros(1, 8, 10, 128))
    cache = SimpleNamespace(layers=[couche, couche])
    assert taille_kv_cache(cache) == 2 * 2 * 8 * 10 * 128 * 4
