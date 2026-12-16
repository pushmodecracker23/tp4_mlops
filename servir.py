# servir.py
"""
SERVIR le champion : une petite API web qui répond aux demandes.

Au démarrage (une seule fois) :
  1. demande au registre quelle version porte l'alias « champion » ;
  2. télécharge son adaptateur (depuis RustFS, via MLflow) ;
  3. le greffe sur le modèle de base.
Ensuite, chaque demande est traitée et MESURÉE (voir src/service.py).

  make servir          # puis http://localhost:8000
    GET  /           une page pour essayer le modèle
    POST /predire    {"phrase": "...", "mode": "lora" | "prompt"}
    GET  /docs       la documentation de l'API (générée par FastAPI)
    GET  /metrics    les mesures, lues par Prometheus toutes les 5 secondes

Le service écoute sur 0.0.0.0 (toutes les interfaces) : Prometheus tourne dans
Docker et doit pouvoir le joindre depuis son conteneur.
"""
import sys

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from mlflow.exceptions import MlflowException
from peft import PeftModel
from prometheus_client import make_asgi_app
from pydantic import BaseModel

from src.config import settings
from src.evaluation import load_prompt
from src.model import load_base_model, telecharger
from src.registre import telecharger_adaptateur
from src.service import ServiceNLU

ETAT = {}


def charger() -> ServiceNLU:
    """Résout l'alias dans le registre, télécharge l'adaptateur, le greffe."""
    alias = settings.service_alias
    print(f"Registre : quelle version porte l'alias « {alias} » ?")
    try:
        version, run_id, adaptateur = telecharger_adaptateur(alias)
    except MlflowException:
        sys.exit(f"\n❌ Aucune version ne porte l'alias « {alias} ». Promeus d'abord "
                 "un champion :  make registre  puis  make promouvoir V=1")
    print(f"   -> version {version} (run {run_id[:8]}), adaptateur : {adaptateur}")
    model, tokenizer = load_base_model(telecharger(settings.model_name))
    model = PeftModel.from_pretrained(model, adaptateur)
    return ServiceNLU(model, tokenizer, load_prompt(settings.prompt_systeme_file),
                      version, alias)


app = FastAPI(title="Service NLU", description="Le champion du registre, servi et mesuré.")
app.mount("/metrics", make_asgi_app())


class Demande(BaseModel):
    phrase: str
    mode: str = "lora"


@app.post("/predire")
def predire(demande: Demande) -> dict:
    try:
        return ETAT["service"].predire(demande.phrase, demande.mode)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.get("/sante")
def sante() -> dict:
    s = ETAT["service"]
    return {"statut": "ok", "version": s.version, "alias": s.alias}


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    s = ETAT["service"]
    return PAGE.replace("{version}", str(s.version)).replace("{alias}", s.alias)


PAGE = """<!doctype html><html lang="fr"><head><meta charset="utf-8">
<title>Service NLU</title><style>
body{font-family:system-ui,sans-serif;max-width:720px;margin:40px auto;padding:0 16px;color:#222}
input{width:100%;padding:10px;font-size:16px;box-sizing:border-box}
button{margin-top:10px;padding:8px 16px;font-size:15px}
pre{background:#f4f4f4;padding:12px;border-radius:6px;white-space:pre-wrap}
small{color:#666}</style></head><body>
<h1>Service NLU</h1>
<p>Modèle servi : <b>version {version}</b> (alias <b>{alias}</b>)</p>
<input id="p" value="mets une alarme à huit heures demain" autofocus>
<label><input type="radio" name="m" value="lora" checked style="width:auto"> LoRA (champion)</label>
<label><input type="radio" name="m" value="prompt" style="width:auto"> modèle de base + prompt</label><br>
<button onclick="go()">Analyser</button>
<pre id="r">…</pre>
<small>API : <a href="/docs">/docs</a> · mesures : <a href="/metrics">/metrics</a></small>
<script>
async function go(){
  const mode=document.querySelector('input[name=m]:checked').value;
  document.getElementById('r').textContent='…';
  const r=await fetch('/predire',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({phrase:document.getElementById('p').value,mode})});
  document.getElementById('r').textContent=JSON.stringify(await r.json(),null,2);
}
document.getElementById('p').addEventListener('keydown',e=>{if(e.key==='Enter')go()});
</script></body></html>"""


if __name__ == "__main__":
    ETAT["service"] = charger()                       # une seule fois, au démarrage
    print("\n✅ Service prêt : http://localhost:8000  "
          f"(version {ETAT['service'].version}, alias {ETAT['service'].alias})\n")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning")
