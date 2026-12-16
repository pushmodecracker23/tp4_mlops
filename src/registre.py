# src/registre.py
"""
Le REGISTRE DE MODÈLES (MLflow Model Registry) : on ne garde plus « le dernier
modèle entraîné », on gère des VERSIONS.

  • Un run (MLflow) = un entraînement, avec ses mesures et son adaptateur.
  • Une VERSION du modèle `nlu-qwen3-lora` = un run qu'on a jugé digne d'être
    livré. Les versions sont numérotées : 1, 2, 3...
  • Un ALIAS = une étiquette qui pointe vers UNE version :
      - challenger : a passé la porte de qualité, attend une décision humaine ;
      - champion   : la version servie aux utilisateurs.

La machine propose (challenger), l'humain décide (champion). Le service charge
toujours « le champion », jamais un numéro de version écrit en dur : promouvoir
une autre version suffit à changer ce qui est servi, sans toucher au code.
"""
import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.config import settings

CHAMPION = "champion"
CHALLENGER = "challenger"


def _client() -> MlflowClient:
    settings.configure_environment()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    return MlflowClient(settings.mlflow_tracking_uri)


def proposer_challenger(run_id: str, mesures: dict) -> int:
    """Crée une nouvelle version à partir de l'adaptateur du run, y attache les
    mesures du test, et lui pose l'alias challenger. Renvoie le numéro."""
    client = _client()
    nom = settings.registry_model_name
    try:
        client.get_registered_model(nom)
    except MlflowException:
        client.create_registered_model(
            nom, description="Qwen3-0.6B + adaptateur LoRA pour la NLU (TP3/TP4)")
    version = client.create_model_version(
        nom, source=f"runs:/{run_id}/lora_adapter", run_id=run_id,
        tags={k: f"{v:.2f}" for k, v in mesures.items()})
    client.set_registered_model_alias(nom, CHALLENGER, version.version)
    return int(version.version)


def _alias_de(client, nom: str) -> dict:
    """{numéro de version: [alias...]}"""
    res = {}
    for alias, version in client.get_registered_model(nom).aliases.items():
        res.setdefault(int(version), []).append(alias)
    return res


def lister() -> list[dict]:
    """Toutes les versions, de la plus récente à la plus ancienne."""
    client = _client()
    nom = settings.registry_model_name
    try:
        alias = _alias_de(client, nom)
    except MlflowException:
        return []
    lignes = []
    for v in client.search_model_versions(f"name='{nom}'"):
        run = client.get_run(v.run_id)
        lignes.append({
            "version": int(v.version),
            "alias": alias.get(int(v.version), []),
            "run": run.info.run_name,
            "pas": run.data.params.get("train_max_steps", "?"),
            "test_intent_acc": v.tags.get("test_intent_acc", "?"),
            "test_exact": v.tags.get("test_exact", "?"),
            "avance_sur_prompt": v.tags.get("avance_sur_prompt", "?"),
        })
    return sorted(lignes, key=lambda x: -x["version"])


def promouvoir(version: int) -> int | None:
    """Pose l'alias champion sur `version`. Renvoie l'ancien champion (pour
    revenir en arrière si besoin)."""
    client = _client()
    nom = settings.registry_model_name
    client.get_model_version(nom, str(version))          # erreur claire si absente
    try:
        ancien = int(client.get_model_version_by_alias(nom, CHAMPION).version)
    except MlflowException:
        ancien = None
    client.set_registered_model_alias(nom, CHAMPION, str(version))
    # Le challenger promu n'est plus un challenger
    try:
        if int(client.get_model_version_by_alias(nom, CHALLENGER).version) == version:
            client.delete_registered_model_alias(nom, CHALLENGER)
    except MlflowException:
        pass
    return ancien


def telecharger_adaptateur(alias: str = CHAMPION) -> tuple[int, str, str]:
    """Résout l'alias -> (version, run_id, dossier local de l'adaptateur).
    L'adaptateur vient de RustFS, via MLflow."""
    client = _client()
    nom = settings.registry_model_name
    v = client.get_model_version_by_alias(nom, alias)
    dossier = mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{nom}@{alias}")
    return int(v.version), v.run_id, dossier
