# src/flows.py
"""
Les deux pipelines du TP4, orchestrés avec Prefect.

Au TP3, main.py (régler) et juger.py (juger) étaient des scripts d'un seul
bloc. Ici, chaque étape devient une TÂCHE (@task) et chaque programme un FLOW
(@flow). L'interface Prefect (http://localhost:4200) montre chaque tâche, son
état (en cours, réussie, en échec) et sa durée.

Le code métier ne change pas : les tâches appellent les mêmes fonctions qu'au
TP3 (src/model.py, src/train.py, src/evaluation.py...). Prefect les ENROBE.

  RÉGLER : Garde-fou des jeux -> Importer les poids de base -> Entrainer
           -> Mesurer sur la validation -> Enregistrer dans MLflow
  JUGER  : Choisir le run -> Importer les poids de base -> Charger l'adaptateur
           -> Lire le prompt -> Porte : lecture du test -> Enregistrer le verdict
           -> Proposer au registre (challenger, seulement si la porte passe)

Les noms des tâches sont SANS ACCENTS : le graphe de l'interface Prefect
n'affiche que les caractères ASCII (une lettre accentuée y disparaîtrait).
"""
import gc
import sys
import time
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from peft import PeftModel
from prefect import flow, get_run_logger, task
from prefect.artifacts import create_link_artifact
from prefect.runtime import flow_run
from transformers import set_seed

from src import data as D
from src.config import settings
from src.evaluation import (
    evaluate_gate, evaluate_split, load_prompt, print_split_report, rows_to_text,
)
from src.model import apply_lora, load_base_model, telecharger
from src.registre import proposer_challenger
from src.tracking import count_sealed_read, log_run, warn_sealed_read
from src.train import train

DOSSIER_ADAPTATEURS = Path("adaptateurs")


def _lien_mlflow(run_id: str) -> str:
    client = MlflowClient(settings.mlflow_tracking_uri)
    exp_id = client.get_run(run_id).info.experiment_id
    return f"{settings.mlflow_tracking_uri}/#/experiments/{exp_id}/runs/{run_id}"


# ── Tâches communes ─────────────────────────────────────────────────────
@task(name="Garde-fou des jeux")
def verifier_donnees() -> None:
    """Le garde-fou du TP3 : aucune phrase partagée entre deux jeux."""
    D.assert_disjoint()
    get_run_logger().info(f"Train: {len(D.get_train_dataset())} | Validation: "
                          f"{len(D.get_validation_dataset())}  (le test reste scellé)")


@task(name="Importer les poids de base", retries=2, retry_delay_seconds=10)
def importer_poids(model_name: str) -> str:
    """Télécharge le modèle de base (ou le trouve dans le cache). Réessaie 2
    fois si le réseau hoquette. Renvoie le dossier local du modèle."""
    dossier = telecharger(model_name)
    get_run_logger().info(f"Modèle de base : {dossier}")
    return dossier


# ── RÉGLER ──────────────────────────────────────────────────────────────
@task(name="Entrainer")
def entrainer(dossier_modele: str, dossier: str) -> dict:
    """Entraîne le LoRA (comme au TP3) et l'enregistre dans `dossier`."""
    # Graine fixe : le patch LoRA part des mêmes valeurs aléatoires à chaque
    # lancement. Mêmes réglages -> même modèle (sur une même machine).
    set_seed(42)
    model, tokenizer = load_base_model(dossier_modele)
    model = apply_lora(model, settings.lora_r, settings.lora_alpha, settings.lora_dropout)
    print("\n=== ENTRAÎNEMENT (NLU) ===")
    model, train_metrics = train(model, tokenizer, D.get_train_dataset(),
                                 D.get_validation_dataset())
    model.save_pretrained(dossier)
    tokenizer.save_pretrained(dossier)
    get_run_logger().info(f"Adaptateur enregistré dans {dossier}/")
    del model                       # libère la mémoire avant l'étape suivante
    gc.collect()
    return {"dossier": dossier, "metrics": train_metrics}


@task(name="Mesurer sur la validation")
def mesurer_validation(dossier_modele: str, entrainement: dict) -> dict:
    """Recharge le modèle de base + l'adaptateur, et mesure la TÂCHE sur la
    validation (comme main.py au TP3)."""
    model, tokenizer = load_base_model(dossier_modele)
    model = PeftModel.from_pretrained(model, entrainement["dossier"])
    val, rows = evaluate_split(model, tokenizer, "validation")
    print_split_report("Mesure sur la VALIDATION (sert à régler)", val, rows)
    get_run_logger().info("Validation : " + "  ".join(f"{k} {v:.0%}" for k, v in val.items()))
    del model
    gc.collect()
    return {"metrics": val, "predictions": rows_to_text(rows)}


@task(name="Enregistrer dans MLflow", retries=2, retry_delay_seconds=10)
def enregistrer_run(reglages: dict, entrainement: dict, mesure: dict) -> str:
    """Crée le run MLflow : réglages, adaptateur (envoyé dans RustFS),
    prédictions et mesures."""
    run_name = f"lora {reglages['train_max_steps']} pas"
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tag("prefect_flow_run", str(flow_run.id))
        mlflow.log_params(reglages)
        mlflow.log_artifacts(entrainement["dossier"], artifact_path="lora_adapter")  # -> RustFS
        log_run({**entrainement["metrics"],
                 "val_intent_acc": mesure["metrics"]["intent_acc"],
                 "val_slot_f1": mesure["metrics"]["slot_f1"],
                 "val_exact": mesure["metrics"]["exact"]},
                texts={"predictions_validation.txt": mesure["predictions"]})
        run_id = run.info.run_id
    get_run_logger().info(f"Run MLflow « {run_name} » : {run_id}")
    create_link_artifact(key="run-mlflow", link=_lien_mlflow(run_id),
                         link_text=run_name, description="Le run dans MLflow")
    return run_id


def _nom_reglage() -> str:
    return f"régler : lora {settings.train_max_steps} pas"


@flow(name="Régler", flow_run_name=_nom_reglage)
def regler() -> str:
    """RÉGLER : entraîner le LoRA et le mesurer sur la VALIDATION. Ne lit
    jamais le test. Chaque lancement donne un run MLflow."""
    settings.configure_environment()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    verifier_donnees()
    dossier_modele = importer_poids(settings.model_name)
    reglages = {
        "model_name": settings.model_name,
        "lora_r": settings.lora_r,
        "lora_alpha": settings.lora_alpha,
        "lora_dropout": settings.lora_dropout,
        "train_max_steps": settings.train_max_steps,
        "train_learning_rate": settings.train_learning_rate,
        "train_eval_steps": settings.train_eval_steps,
        "task": "nlu",
    }
    dossier = str(DOSSIER_ADAPTATEURS /
                  f"lora-{settings.train_max_steps}pas-{time.strftime('%Y%m%d-%H%M%S')}")
    entrainement = entrainer(dossier_modele, dossier)
    mesure = mesurer_validation(dossier_modele, entrainement)
    run_id = enregistrer_run(reglages, entrainement, mesure)
    get_run_logger().info("Terminé. Compare tes runs dans MLflow, puis juge le "
                          "meilleur :  make juger")
    return run_id


# ── JUGER ───────────────────────────────────────────────────────────────
@task(name="Choisir le run (validation)")
def choisir_run(run_id: str | None) -> str:
    """Le meilleur run selon la VALIDATION (comme au TP3). Le test n'intervient pas."""
    client = MlflowClient(settings.mlflow_tracking_uri)
    if run_id:
        return run_id
    exp = client.get_experiment_by_name(settings.mlflow_experiment_name)
    runs = [] if exp is None else client.search_runs(
        [exp.experiment_id],
        filter_string="metrics.val_intent_acc >= 0 and attributes.status = 'FINISHED'",
        order_by=["metrics.val_intent_acc DESC", "metrics.val_exact DESC",
                  "metrics.best_val_loss ASC"])
    if not runs:
        raise RuntimeError("Aucun run mesuré sur la validation : lance d'abord  make run")
    lignes = ["Runs candidats, classés sur la VALIDATION :"]
    for r in runs:
        m = r.data.metrics
        lignes.append(f"   {r.info.run_name:<16} val_intent_acc={m.get('val_intent_acc', 0):.0%}"
                      f"  val_exact={m.get('val_exact', 0):.0%}  ({r.info.run_id[:8]})")
    get_run_logger().info("\n".join(lignes))
    return runs[0].info.run_id


@task(name="Charger l'adaptateur", retries=2, retry_delay_seconds=10)
def recuperer_adaptateur(run_id: str) -> str:
    """Télécharge l'adaptateur du run depuis RustFS (via MLflow)."""
    return mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="lora_adapter")


@task(name="Lire le prompt")
def lire_prompt(chemin: str) -> str:
    """Le prompt de la colonne base+prompt, choisi sur la validation (TP3)."""
    if not Path(chemin).is_file():
        raise FileNotFoundError(f"Fichier de prompt introuvable : {chemin} "
                                "(vérifie PROMPT_SYSTEME_FILE dans .env)")
    get_run_logger().info(f"Prompt de la colonne base+prompt : {chemin}")
    return load_prompt(chemin)


@task(name="Porte : lecture du test")
def porte_qualite(dossier_modele: str, adaptateur: str, prompt: str) -> dict:
    """LIT LE TEST : une lecture de plus au compteur, puis les 3 colonnes."""
    model, tokenizer = load_base_model(dossier_modele)
    model = PeftModel.from_pretrained(model, adaptateur)
    warn_sealed_read("test", count_sealed_read("test"))
    res = evaluate_gate(model, tokenizer, prompt)
    get_run_logger().info(
        f"LoRA intent_acc {res['lora']['intent_acc']:.0%}, base+prompt "
        f"{res['base_prompt']['intent_acc']:.0%}, avance {res['margin_over_prompt']*100:+.0f} points"
        f" -> {'PASS' if res['gate_passed'] else 'FAIL'}")
    res["predictions"] = rows_to_text(res.pop("lora_rows"))
    return res


@task(name="Enregistrer le verdict", retries=2, retry_delay_seconds=10)
def enregistrer_verdict(run_id: str, res: dict) -> None:
    """Ajoute le jugement au run MLflow (comme juger.py au TP3)."""
    with mlflow.start_run(run_id=run_id):
        mlflow.set_tags({"gate_passed": str(res["gate_passed"]),
                         "prompt_porte": settings.prompt_systeme_file})
        log_run({
            "test_lora_intent_acc": res["lora"]["intent_acc"],
            "test_lora_slot_f1": res["lora"]["slot_f1"],
            "test_lora_exact": res["lora"]["exact"],
            "test_base_intent_acc": res["base"]["intent_acc"],
            "test_base_prompt_intent_acc": res["base_prompt"]["intent_acc"],
            "test_margin_over_prompt": res["margin_over_prompt"],
            "gate_passed": 1.0 if res["gate_passed"] else 0.0,
        }, texts={"predictions_test.txt": res["predictions"]})
    create_link_artifact(key="run-mlflow", link=_lien_mlflow(run_id),
                         description="Le run jugé, dans MLflow")


@task(name="Proposer au registre")
def proposer(run_id: str, res: dict) -> int | None:
    """Si la porte passe : nouvelle version du modèle, avec l'alias challenger.
    Sinon : rien. La promotion en champion reste une décision HUMAINE."""
    log = get_run_logger()
    if not res["gate_passed"]:
        log.info("Porte : FAIL -> aucun challenger proposé.")
        return None
    version = proposer_challenger(run_id, {
        "test_intent_acc": res["lora"]["intent_acc"],
        "test_slot_f1": res["lora"]["slot_f1"],
        "test_exact": res["lora"]["exact"],
        "avance_sur_prompt": res["margin_over_prompt"],
    })
    log.info(f"Porte : PASS -> version {version} de « {settings.registry_model_name} »,"
             f" alias challenger. Pour la servir :  make promouvoir V={version}")
    return version


@flow(name="Juger", flow_run_name="juger")
def juger(run_id: str | None = None) -> int | None:
    """JUGER : la porte de qualité sur le TEST SCELLÉ, pour le meilleur run
    selon la validation (ou le run_id donné). Si elle passe, le run devient
    une version « challenger » du registre."""
    settings.configure_environment()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    run_id = choisir_run(run_id)
    get_run_logger().info(f"Run jugé : {run_id}")
    dossier_modele = importer_poids(settings.model_name)
    adaptateur = recuperer_adaptateur(run_id)
    prompt = lire_prompt(settings.prompt_systeme_file)   # avant de lire le test
    res = porte_qualite(dossier_modele, adaptateur, prompt)
    enregistrer_verdict(run_id, res)
    return proposer(run_id, res)


def lancer(flow_fn, *args) -> None:
    """Point d'entrée commun de main.py et juger.py : un message court en cas
    d'échec (la trace complète est dans l'interface Prefect)."""
    try:
        flow_fn(*args)
    except Exception as exc:  # noqa: BLE001
        sys.exit(f"\n❌ Pipeline en échec : {exc}\n"
                 "   Ouvre http://localhost:4200 : l'étape en échec est en rouge.")
