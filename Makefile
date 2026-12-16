.PHONY: setup health ui test run juger registre promouvoir servir trafic trafic-prompt trafic-derive clean

## ── La plateforme ───────────────────────────────────────────────────────
setup:          ## Démarrer toute la plateforme (Docker) et attendre qu'elle soit prête
	docker compose up -d
	@echo "Attente de MLflow (1re fois : quelques minutes, le temps d'installer boto3)..."
	@for i in $$(seq 1 60); do curl -sf http://localhost:5000/health >/dev/null && echo "MLflow est prêt" && break; sleep 5; done
	@for i in $$(seq 1 30); do curl -sf http://localhost:4200/api/health >/dev/null && echo "Prefect est prêt" && break; sleep 2; done
	@for i in $$(seq 1 30); do curl -sf http://localhost:3000/api/health >/dev/null && echo "Grafana est prêt" && break; sleep 2; done
	docker compose ps -a
	@$(MAKE) --no-print-directory ui

health:         ## État des services (-a : affiche aussi rustfs-setup, terminé)
	docker compose ps -a

ui:             ## Les adresses des interfaces
	@echo ""
	@echo "  Prefect    http://localhost:4200   les pipelines, étape par étape"
	@echo "  MLflow     http://localhost:5000   expériences et registre (mode Model training)"
	@echo "  RustFS     http://localhost:9001   les fichiers (rustfsadmin / rustfsadmin)"
	@echo "  Grafana    http://localhost:3000   les tableaux de bord"
	@echo "  Prometheus http://localhost:9090   les mesures brutes"
	@echo "  Service    http://localhost:8000   le modèle en service (après make servir)"
	@echo ""

test:           ## Tests unitaires
	uv run --with pytest pytest -q

## ── Partie 1 : entraîner ────────────────────────────────────────────────
run:            ## RÉGLER : entraîner + mesurer sur la VALIDATION (pipeline Prefect)
	uv run python main.py

## ── Partie 2 : juger et choisir le champion ─────────────────────────────
juger:          ## JUGER : porte de qualité sur le TEST ; si PASS -> challenger
	uv run python juger.py

registre:       ## Les versions du modèle, leurs alias et leurs scores
	uv run python registre.py

promouvoir:     ## La version V devient le champion :  make promouvoir V=1
	@test -n "$(V)" || (echo "Indique la version :  make promouvoir V=1" && exit 1)
	uv run python registre.py promouvoir $(V)

## ── Partie 3 : servir et surveiller ─────────────────────────────────────
servir:         ## Servir le champion sur http://localhost:8000 (Ctrl+C pour arrêter)
	uv run python servir.py

trafic:         ## Envoyer du trafic NORMAL au service (champion LoRA)
	uv run python trafic.py --jeu normal --mode lora

trafic-prompt:  ## Le même trafic, servi par le modèle de BASE + prompt
	uv run python trafic.py --jeu normal --mode prompt

trafic-derive:  ## Envoyer du trafic qui DÉRIVE (autres sujets, phrases longues)
	uv run python trafic.py --jeu derive --mode lora

clean:          ## Tout arrêter (runs, versions et tableaux de bord sont conservés)
	docker compose down
