# TP4 — La chaîne MLOps complète : entraîner, juger, servir, surveiller

```
make setup     # toute la plateforme (Docker) : RustFS, MLflow, Prefect, Prometheus, Grafana
uv sync

# Partie 1 — entraîner
make run                 # pipeline Régler (Prefect) : entraîner + mesurer sur la validation

# Partie 2 — juger et choisir le champion
make juger               # porte de qualité sur le test ; PASS -> version « challenger »
make registre            # les versions du modèle et leurs alias
make promouvoir V=1      # la version 1 devient le « champion »

# Partie 3 — servir et surveiller
make servir              # le champion en service sur http://localhost:8000
make trafic              # (2e terminal) du trafic normal
make trafic-prompt       # le même trafic, servi par le modèle de base + prompt
make trafic-derive       # du trafic qui dérive
```

`make ui` affiche les adresses des interfaces. Guide pas à pas : **TP_GUIDE_TP4.md**.
