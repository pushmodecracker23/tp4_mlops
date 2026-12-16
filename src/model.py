# src/model.py
"""Télécharger le modèle de base, le charger, y greffer le LoRA."""
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


def telecharger(model_name: str) -> str:
    """Télécharge le modèle (ou le trouve dans le cache de Hugging Face) et
    renvoie le DOSSIER local qui le contient. Ce dossier porte la révision
    exacte du modèle : .../snapshots/<révision>."""
    if Path(model_name).is_dir():          # déjà un dossier sur le disque
        return model_name
    return snapshot_download(model_name)


def load_base_model(dossier_modele: str):
    """Charge le modèle + tokenizer depuis le dossier local (float32 : rapide
    sur CPU). Charger depuis un dossier local évite toute question au Hub
    pendant l'entraînement."""
    tokenizer = AutoTokenizer.from_pretrained(dossier_modele)
    model = AutoModelForCausalLM.from_pretrained(dossier_modele, dtype=torch.float32)
    return model, tokenizer


def apply_lora(model, r: int, alpha: int, dropout: float):
    """Greffe le patch LoRA (on n'entraîne que ~0,2 % des paramètres)."""
    config = LoraConfig(
        r=r, lora_alpha=alpha, lora_dropout=dropout,
        target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model
