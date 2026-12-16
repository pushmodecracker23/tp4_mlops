# src/service.py
"""
Le SERVICE : répondre à des demandes, une par une, et MESURER chaque réponse.

Deux familles de mesures, exposées à Prometheus (puis affichées par Grafana) :

1. La PERFORMANCE (comment le modèle tourne)
   • latence : le temps de réponse d'une demande ;
   • tokens générés par seconde ;
   • taille du KV CACHE : pendant la génération, le modèle garde en mémoire,
     pour chaque token déjà lu, ses « clés » et « valeurs » d'attention, afin
     de ne pas les recalculer au token suivant. Cette mémoire grandit avec la
     longueur du texte (prompt + réponse). Pour Qwen3-0.6B en float32 :
       2 (clé + valeur) x 28 couches x 8 têtes x 128 nombres x 4 octets
       = 224 Ko par token.

2. La DÉRIVE DES DONNÉES (ce que les utilisateurs demandent)
   En production, on n'a pas les bonnes réponses : impossible de calculer un
   score. On surveille donc les ENTRÉES et les PRÉDICTIONS, comparées à une
   RÉFÉRENCE tirée des jeux d'entraînement et de validation :
   • longueur des phrases (en mots) ;
   • part de mots INCONNUS (jamais vus dans le train) ;
   • répartition des intentions prédites.
"""
import re
import threading
import time
from statistics import mean

from prometheus_client import Counter, Gauge, Histogram

from src import data as D

# ── Les mesures exposées sur /metrics ───────────────────────────────────
REQUETES = Counter("nlu_requetes_total", "Demandes traitées",
                   ["mode", "intention"])
LATENCE = Histogram("nlu_latence_secondes", "Temps de réponse d'une demande", ["mode"],
                    buckets=(0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 8, 13, 20))
TOKENS_GENERES = Counter("nlu_tokens_generes_total", "Tokens produits par le modèle", ["mode"])
TOKENS_PROMPT = Histogram("nlu_tokens_prompt", "Tokens lus par le modèle (prompt complet)",
                          ["mode"], buckets=(10, 20, 30, 50, 100, 200, 400, 800, 1600))
KV_CACHE = Histogram("nlu_kv_cache_octets", "Taille du KV cache en fin de génération",
                     ["mode"], buckets=[m * 1024 * 1024 for m in
                                        (2, 5, 10, 20, 50, 100, 200, 400)])
LONGUEUR = Histogram("nlu_longueur_phrase_mots", "Longueur des demandes (mots)",
                     buckets=(2, 4, 6, 8, 10, 12, 15, 20, 25, 30, 40))
INCONNUS = Histogram("nlu_mots_inconnus_ratio", "Part de mots jamais vus dans le train",
                     buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0))
REFERENCE = Gauge("nlu_reference", "Valeur de référence (jeux d'entraînement)", ["mesure"])
MODELE = Gauge("nlu_modele_info", "Version du modèle servie", ["version", "alias"])

_MOT = re.compile(r"[a-zàâäçéèêëîïôöùûüÿœæ0-9]+")


def mots(phrase: str) -> list[str]:
    """Les mots d'une phrase, en minuscules (« l'alarme » -> l, alarme)."""
    return _MOT.findall(phrase.lower())


def part_inconnus(phrase: str, vocabulaire: set[str]) -> float:
    """Part des mots de la phrase qui ne sont pas dans le vocabulaire."""
    m = mots(phrase)
    return sum(1 for x in m if x not in vocabulaire) / len(m) if m else 0.0


def taille_kv_cache(cache) -> int:
    """Octets occupés par le KV cache : on additionne les tenseurs de clés et
    de valeurs de toutes les couches."""
    total = 0
    for couche in cache.layers:
        for t in (couche.keys, couche.values):
            total += t.numel() * t.element_size()
    return total


def reference() -> dict:
    """La RÉFÉRENCE de la dérive, tirée des données d'entraînement :
    vocabulaire du train, longueur moyenne des phrases du train, part de mots
    inconnus sur la validation (des phrases neuves, mais du bon domaine)."""
    train = [u for u, _ in D.examples_for_prompt("train")]
    val = [u for u, _ in D.examples_for_prompt("validation")]
    vocab = {m for p in train for m in mots(p)}
    return {
        "vocabulaire": vocab,
        "longueur_mots": mean(len(mots(p)) for p in train),
        "mots_inconnus": mean(part_inconnus(p, vocab) for p in val),
    }


class ServiceNLU:
    """Le modèle chargé UNE fois, et une méthode pour répondre."""

    def __init__(self, model, tokenizer, prompt_systeme: str, version: int, alias: str):
        self.model, self.tokenizer = model, tokenizer
        self.prompt_systeme = prompt_systeme
        self.version, self.alias = version, alias
        self.ref = reference()
        self._verrou = threading.Lock()    # une génération à la fois
        model.eval()
        REFERENCE.labels("longueur_mots").set(self.ref["longueur_mots"])
        REFERENCE.labels("mots_inconnus").set(self.ref["mots_inconnus"])
        MODELE.labels(str(version), alias).set(1)

    def predire(self, phrase: str, mode: str = "lora") -> dict:
        """mode="lora"   : le modèle fine-tuné (le champion), sans prompt ;
        mode="prompt" : le modèle de BASE guidé par le prompt système (la
        colonne base+prompt du TP3), pour comparer les coûts."""
        if mode not in ("lora", "prompt"):
            raise ValueError("mode doit valoir 'lora' ou 'prompt'")
        messages = []
        if mode == "prompt":
            messages.append({"role": "system", "content": self.prompt_systeme})
        messages.append({"role": "user", "content": phrase})
        entree = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, enable_thinking=False,
            return_tensors="pt", return_dict=True)

        with self._verrou:
            debut = time.perf_counter()
            if mode == "prompt":
                with self.model.disable_adapter():
                    sortie = self._generer(entree)
            else:
                sortie = self._generer(entree)
            duree = time.perf_counter() - debut

        n_prompt = entree["input_ids"].shape[-1]
        n_gen = sortie.sequences.shape[-1] - n_prompt
        texte = self.tokenizer.decode(sortie.sequences[0][n_prompt:],
                                      skip_special_tokens=True).strip()
        intention, slots = D.parse_target(texte)
        kv = taille_kv_cache(sortie.past_key_values)
        inconnus = part_inconnus(phrase, self.ref["vocabulaire"])
        hors = intention not in D.ALLOWED_INTENTS

        # Les mesures pour Prometheus
        REQUETES.labels(mode, intention if not hors else "hors_ontologie").inc()
        LATENCE.labels(mode).observe(duree)
        TOKENS_GENERES.labels(mode).inc(n_gen)
        TOKENS_PROMPT.labels(mode).observe(n_prompt)
        KV_CACHE.labels(mode).observe(kv)
        LONGUEUR.observe(len(mots(phrase)))
        INCONNUS.observe(inconnus)

        return {
            "phrase": phrase, "mode": mode, "version": self.version,
            "reponse": texte, "intention": intention,
            "slots": dict(sorted(slots)),
            "latence_s": round(duree, 3),
            "tokens_prompt": n_prompt, "tokens_generes": n_gen,
            "tokens_par_seconde": round(n_gen / duree, 1) if duree > 0 else None,
            "kv_cache_mo": round(kv / 1024 / 1024, 2),
            "mots_inconnus": round(inconnus, 2),
        }

    def _generer(self, entree):
        return self.model.generate(
            **entree, max_new_tokens=40, do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id,
            return_dict_in_generate=True)
