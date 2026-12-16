# TP4 guidé — La chaîne MLOps complète : entraîner, juger, servir, surveiller

**Public :** débutant. **Pré-requis :** TP3 fait (régler sur la validation,
juger une fois sur le test, comparer au prompt), Docker et uv installés,
**8 Go de mémoire** au moins.
**Durée :** 3 heures, en trois parties d'environ une heure.

**Idée :** au TP3, tu as entraîné et jugé un modèle NLU avec deux scripts. Ici,
tu le fais passer par **toute une chaîne de production**, comme dans une
entreprise :

```
   données ─> Régler (Prefect) ─> run + adaptateur (MLflow + RustFS)
          ─> Juger (Prefect)  ─> version « challenger » (registre MLflow)
          ─> toi : « promouvoir » ─> version « champion »
          ─> Servir (API) ─> mesures (Prometheus) ─> tableaux de bord (Grafana)
```

Le code est **fourni et complet**. Ton travail : lancer chaque étape, **savoir
où regarder** dans chaque interface, et **comprendre** ce que tu vois.

| Partie | Ce que tu fais | Interfaces |
|---|---|---|
| **1. La plateforme et l'entraînement** | démarrer la plateforme, entraîner, retrouver le résultat partout | Prefect, Grafana, MLflow, RustFS, Prometheus |
| **2. Juger et désigner le champion** | comparer deux réglages, passer la porte de qualité, promouvoir un champion | Prefect, MLflow (registre), RustFS |
| **3. Servir et surveiller** | mettre le champion en service, lui envoyer du trafic, lire la performance et la dérive | le service, Grafana |

> Convention : un cadre `comme ceci` = commande à taper dans un terminal,
> **depuis le dossier `tp4`** (celui qui contient `main.py` et `.env`).

---

## 0. Avant la séance

La première fois, la plateforme télécharge ses images Docker (environ 3 Go).
Fais-le **avant** la séance, sur une bonne connexion :

```
make setup
uv sync
```

Le modèle Qwen3-0.6B est normalement déjà sur ton disque depuis le TP3. Sinon,
le premier entraînement le télécharge (1,5 Go).

---

# Partie 1 — La plateforme et l'entraînement (≈ 1 h)

## 1. Démarrer la plateforme

Si une plateforme d'un TP précédent tourne encore, arrête-la d'abord : dans son
dossier, `make clean`. Puis, dans le dossier `tp4` :

```
make setup
```

👀 **À regarder :** `MLflow est prêt`, `Prefect est prêt`, `Grafana est prêt`,
puis la liste des **7 conteneurs** :

| Conteneur | Rôle | État attendu |
|---|---|---|
| `tp4-rustfs` | le stockage des fichiers (compatible S3) | Up |
| `tp4-rustfs-setup` | crée le bucket une fois, puis s'arrête | **Exited (0)**, c'est normal |
| `tp4-mlflow` | les expériences et le **registre** de modèles | Up |
| `tp4-prefect` | l'orchestration des pipelines | Up |
| `tp4-node-exporter` | mesure la machine (CPU, mémoire) | Up |
| `tp4-prometheus` | collecte les mesures toutes les 5 secondes | Up |
| `tp4-grafana` | affiche les mesures en tableaux de bord | Up |

Certains affichent aussi `(healthy)` : leur contrôle de santé a réussi. Juste
après le démarrage, `(health: starting)` est normal.

À la fin, `make setup` affiche les adresses des interfaces. Tu peux les
réafficher à tout moment avec `make ui`.

Vérifie aussi que tout est en place côté code :

```
make test
```

👀 **À regarder :** `8 passed`.

---

## 2. Le tour des interfaces

Ouvre chaque interface dans un onglet de ton navigateur. Elles sont presque
vides pour l'instant : tu vas les voir se remplir.

### 2.1 Prefect — http://localhost:4200 : les pipelines

Prefect **orchestre** : il lance les étapes d'un programme dans l'ordre, et
montre où en est chacune. Trois mots à connaître :

- **Tâche** (`@task`) : une étape nommée, par exemple « Entrainer ».
- **Flow** (`@flow`) : le pipeline, une suite de tâches. Ce TP en a deux :
  **Régler** (entraîner) et **Juger** (passer la porte de qualité).
- **Run** : une exécution. Chaque `make run` crée un run du flow Régler.

À la première visite, une fenêtre « Join the Prefect Community » s'ouvre :
clique sur **Skip**. La page **Runs** est vide.

### 2.2 MLflow — http://localhost:5000 : les expériences et le registre

Tu le connais depuis le TP2. Clique sur **Model training** en haut à gauche
(sinon l'interface affiche le mode « GenAI », qui ne nous sert pas). Le menu de
gauche propose **Experiments** et, nouveau pour toi, **Model registry**.

### 2.3 RustFS — http://localhost:9001 : les fichiers

Connecte-toi avec `rustfsadmin` / `rustfsadmin`. Tu vois un **bucket** (un
dossier de premier niveau) : `mlflow-artifacts`, vide pour l'instant. C'est là
que MLflow dépose les fichiers des runs.

### 2.4 Prometheus — http://localhost:9090 : les mesures brutes

Prometheus **lit des mesures** toutes les 5 secondes et les garde en mémoire.
Menu **Status > Target health** : les deux sources qu'il lit.

- `machine` : **UP**. C'est node-exporter, qui mesure ta machine.
- `service-nlu` : **DOWN**, et c'est normal. C'est le service du modèle, que tu
  lanceras à la partie 3.

### 2.5 Grafana — http://localhost:3000 : les tableaux de bord

Grafana **affiche** les mesures de Prometheus. Tu arrives directement sur le
tableau **« 1 · Machine »** : CPU utilisé, mémoire utilisée, et leurs courbes.
Le menu **Dashboards**, dossier **TP4**, contient aussi « 2 · Service NLU »
(partie 3).

Tu n'as rien configuré : la source de données et les tableaux de bord sont des
**fichiers** du projet (`monitoring/`), chargés au démarrage. En production, on
ne dessine pas ses tableaux de bord à la main : on les **versionne comme du
code**.

> **La chaîne de la supervision :** node-exporter (ou le service) **produit**
> des mesures, Prometheus les **collecte**, Grafana les **affiche**.

---

## 3. Lancer le fine-tuning

Place côte à côte **Prefect** (page Runs) et **Grafana** (« 1 · Machine »),
puis lance :

```
make run
```

C'est le même entraînement qu'au TP3 (150 pas). Compte 5 à 7 minutes.

👀 **À regarder, dans le terminal :**

1. `Beginning flow run 'régler : lora 150 pas'`, puis `View at
   http://localhost:4200/runs/flow-run/…` : le lien direct vers ce run.
2. Une ligne par tâche qui se termine : `Task run 'Garde-fou des jeux-…' -
   Finished in state Completed()`.
3. L'entraînement habituel (`loss`, `eval_loss`), puis la mesure sur la
   validation, comme au TP3.

👀 **À regarder, dans Prefect :** clique sur le run `régler : lora 150 pas`.
En haut, le **graphe** : une barre par tâche, placée dans le temps. Les
flèches montrent ce qui dépend de quoi :

```
Garde-fou des jeux ──────────┐
Importer les poids de base ──┴─> Entrainer ─> Mesurer sur la validation ─> Enregistrer dans MLflow
```

La barre « Entrainer » s'allonge en direct : c'est l'étape en cours.

👀 **À regarder, dans Grafana :** pendant l'entraînement, le **CPU monte près
de 100 %**, et la **mémoire utilisée** grimpe de 2 à 3 Go quand le modèle se
charge. L'entraînement tourne sur ta machine (`uv run`), c'est donc elle que tu
vois travailler.

> Les noms des tâches n'ont **pas d'accents** (« Entrainer ») : le graphe de
> Prefect n'affiche que les caractères simples.

---

## 4. Retrouver le résultat partout

Quand le terminal affiche `Finished in state Completed()` pour le flow :

**Dans Prefect**, sur la page du run :

- la **longueur des barres** : « Entrainer » prend presque tout le temps ;
- l'onglet **Logs** : la ligne `Validation : intent_acc …  slot_f1 …  exact …`
  (par exemple 100 %, 68 %, 50 %) ;
- l'onglet **Artifacts** : un lien **run-mlflow**, qui ouvre ce run dans MLflow.

**Dans MLflow** (Model training > Experiments > `tp4-nlu-cycle`), clique sur le
run **`lora 150 pas`** :

- onglet **Overview**, cadre **Metrics** : `val_intent_acc`, `val_slot_f1`,
  `val_exact`, `best_val_loss` ; cadre **Parameters** : `train_max_steps`,
  `lora_r`, `train_learning_rate`… ; à droite, **Run ID** : l'identifiant du run ;
- onglet **Artifacts** : le dossier **`lora_adapter`** et
  `predictions_validation.txt` (les réponses du modèle sur la validation, comme
  au TP3).

**Dans RustFS** : `mlflow-artifacts` > `1` > le dossier au nom du run (son
identifiant, visible dans MLflow) > `artifacts` > `lora_adapter`. Tu y trouves
les vrais fichiers, dont **`adapter_model.safetensors`, environ 4,4 Mio**.

> **Question :** le modèle Qwen3-0.6B pèse 1,5 Go. Pourquoi le fichier appris
> ne pèse-t-il que 4,4 Mio ? Qu'est-ce que MLflow garde, et qu'est-ce que RustFS
> garde ?

**Ce qu'il faut retenir de la partie 1 :** une seule commande a laissé des
traces à quatre endroits. Prefect sait **comment** ça s'est passé (étapes,
durées). MLflow sait **ce qu'on a obtenu** (réglages, scores). RustFS garde
**les fichiers**. Grafana montre **ce que la machine a consommé**.

---

# Partie 2 — Juger et désigner le champion (≈ 1 h)

## 5. Un second réglage, pour comparer

Dans `.env`, mets **`TRAIN_MAX_STEPS=60`**, puis :

```
make run
```

Environ 3 minutes. 👀 **À regarder :** la validation est **nettement moins
bonne**, par exemple `intent_acc 30%`. 60 pas ne suffisent pas pour apprendre
l'ontologie.

**Compare dans MLflow :** dans l'expérience `tp4-nlu-cycle`, coche les deux
runs, puis **Compare**. Ou bien, dans la liste des runs, ajoute les colonnes
`val_intent_acc` et `val_exact` avec le bouton **Columns**.

Remets ensuite **`TRAIN_MAX_STEPS=150`** dans `.env`.

---

## 6. Juger : la porte de qualité

```
make juger
```

Environ 3 minutes. C'est la porte du TP3, en pipeline. Dans Prefect, le flow
**Juger** fait 7 tâches :

```
Choisir le run (validation) ─> Importer les poids de base ─> Charger l'adaptateur
  ─> Lire le prompt ─> Porte : lecture du test ─> Enregistrer le verdict ─> Proposer au registre
```

👀 **À regarder, dans le terminal :**

1. **Choisir le run** : le run choisi est le meilleur **sur la validation**,
   donc `lora 150 pas`. Le test n'intervient pas dans ce choix.
2. `🔒 Première lecture du TEST SCELLÉ`, puis le tableau des trois colonnes.
   Par exemple :

   ```
                         LoRA          base   base+prompt
     intent_acc          100%            0%           67%
     ...
      avance LoRA vs base+prompt : +33 points
      GATE : PASS ✅  (seuil intent >= 70%, marge >= 30%)
   ```

3. **Proposer au registre** : `Porte : PASS -> version 1 de « nlu-qwen3-lora »,
   alias challenger.`

### Le registre de modèles, en trois mots

Jusqu'ici, chaque entraînement produisait un run, et rien ne disait **lequel
on livre**. Le **registre** répond à cette question :

- une **version** du modèle `nlu-qwen3-lora` : un run jugé digne d'être livré.
  Les versions sont numérotées : 1, 2, 3… ;
- un **alias** : une étiquette qui pointe vers une version :
  - **`challenger`** : a passé la porte, attend une décision ;
  - **`champion`** : la version **servie** aux utilisateurs.

Le pipeline pose `challenger` tout seul, mais **jamais** `champion`. **La
machine propose, l'humain décide.**

---

## 7. Promouvoir le champion

```
make registre
```

👀 **À regarder :**

```
 version  alias                  run              test intent test exact avance/prompt
       1  challenger             lora 150 pas           100 %       42 %       +33 pts
```

Regarde aussi dans **MLflow > Model registry > `nlu-qwen3-lora`** : la
version 1, son alias `@ challenger`, et ses **tags** (les scores du test). À la
première visite, une fenêtre présente le nouveau registre : ferme-la.

Tu as vu les scores, tu décides de servir cette version (on le fait en ligne
de commande ; le bouton **Promote model** de MLflow sert à autre chose) :

```
make promouvoir V=1
```

👀 **À regarder :** `✅ La version 1 est maintenant le champion.` Recharge la
page du registre dans MLflow : l'alias est devenu **`@ champion`**.

**Où est le champion, physiquement ?** Suis la chaîne des pointeurs. Dans
MLflow, clique sur **Version 1** : la ligne **Source Run** indique le run
d'origine (`lora 150 pas`). Ce run
pointe vers son artefact `lora_adapter`, et cet artefact, ce sont les fichiers
que tu as vus dans RustFS au chapitre 4. Le « champion » n'est donc pas un
fichier : c'est une **étiquette**, qui mène aux fichiers.

> **Question :** pourquoi le service (partie 3) charge-t-il « le champion » et
> non « la version 1 » ? Que faut-il faire pour servir une autre version ?

---

## 8. La porte protège le registre

Que se passe-t-il si l'on juge le run à 60 pas ? Il faut d'abord son
**identifiant** (**Run ID**) : 32 caractères, par exemple
`7c378c6e6b404035976180f98de9b34c`. Tu le trouves à trois endroits :

- **dans MLflow** (le plus simple) : Model training > Experiments >
  `tp4-nlu-cycle`, clique sur le run **`lora 60 pas`**. À droite, dans le cadre
  **About this run**, ligne **Run ID** : le petit bouton à côté le copie ;
- **dans le terminal**, à la fin de `make run` :
  `Run MLflow « lora 60 pas » : 7c378c6e…`. C'est aussi la fin de l'adresse
  affichée sur la ligne `🏃 View run lora 60 pas at: http://localhost:5000/#/experiments/1/runs/…` ;
- **dans Prefect** : le run « régler : lora 60 pas », onglet **Logs**, ligne de
  la tâche « Enregistrer dans MLflow ».

Il faut l'identifiant **complet** : la liste « Runs candidats » de `make juger`
n'en montre que les 8 premiers caractères. Puis :

```
uv run python juger.py <identifiant du run>
```

👀 **À regarder :**

```
                      LoRA          base   base+prompt
  intent_acc           33%            0%           67%
   avance LoRA vs base+prompt : -33 points
   GATE : FAIL ❌
Porte : FAIL -> aucun challenger proposé.
```

Le modèle mal entraîné fait **moins bien que le simple prompt** : la porte le
refuse, et **aucune version** n'entre dans le registre (`make registre` ne
change pas). Le flow, lui, est vert : le pipeline a bien fonctionné, il a
simplement dit non.

Le terminal affiche aussi `⚠️ TEST SCELLÉ lu 2 fois`. Ce n'est pas une faute :
tu as jugé un candidat **figé**, sans rien régler d'après le test. Mais le
compteur le rappelle, comme au TP3 : chaque lecture doit pouvoir se justifier.

> **Revenir en arrière.** Si un nouveau champion déçoit, il suffit de
> repromouvoir l'ancien : `make promouvoir V=<ancienne version>`. Les versions ne
> sont jamais effacées : on garde tout l'historique.

---

# Partie 3 — Servir et surveiller (≈ 1 h)

## 9. Mettre le champion en service

Dans un **premier terminal** :

```
make servir
```

👀 **À regarder :**

```
Registre : quelle version porte l'alias « champion » ?
   -> version 1 (run …), adaptateur : /tmp/…
✅ Service prêt : http://localhost:8000  (version 1, alias champion)
```

Le service a **demandé au registre** quelle version servir, **téléchargé** son
adaptateur depuis RustFS, et l'a greffé sur le modèle de base. Il le fait **une
seule fois**, au démarrage. Ce terminal reste occupé tant que le service tourne.
Le modèle chargé occupe environ 2,5 Go de mémoire : n'entraîne pas en même
temps.

**Essaie-le :** ouvre **http://localhost:8000**, tape une phrase et clique sur
**Analyser**. La réponse contient l'intention, les slots, et des mesures :
`latence_s`, `tokens_prompt`, `kv_cache_mo`…

L'adresse **http://localhost:8000/docs** présente l'API : c'est par elle qu'une
application appellerait le modèle (`POST /predire`). Tu peux l'essayer
directement depuis cette page (**Try it out**).

Dans **Prometheus > Status > Target health**, `service-nlu` est maintenant
**UP** : Prometheus lit `http://localhost:8000/metrics` toutes les 5 secondes.

---

## 10. La performance et le KV cache

Ouvre dans Grafana le tableau **« 2 · Service NLU »**. Dans un **second
terminal** :

```
make trafic
```

Le script joue des utilisateurs : il envoie 32 demandes normales (des phrases
du domaine, mais nouvelles), une par une. Environ 1 minute.

👀 **À regarder, ligne « Le service » :** la **version servie**, les **demandes
par minute**, la **latence moyenne** (environ 2 s par demande sur un portable)
et les **tokens générés par seconde**.

👀 **À regarder, ligne « Le KV cache » :** environ **6 à 7 Mo** par demande.

**Le KV cache, c'est quoi ?** Pour écrire sa réponse, le modèle produit un token
à la fois, et chaque nouveau token « regarde » tous les précédents (c'est
l'attention). Pour ne pas tout recalculer à chaque token, il garde en mémoire,
pour chaque token déjà lu, ses **clés** et ses **valeurs** d'attention : c'est
le **KV cache** (Key-Value : clé-valeur). Pour Qwen3-0.6B en float32 :

```
2 (clé + valeur) x 28 couches x 8 têtes x 128 nombres x 4 octets = 224 Ko par token
```

Une demande d'environ 30 tokens (la phrase, le modèle de conversation et la
réponse) occupe donc environ 7 Mo. **Le KV cache grandit avec la longueur du
texte.** C'est souvent lui, et non le modèle, qui limite le nombre de demandes
qu'un serveur peut traiter en même temps.

---

## 11. Le coût d'un prompt

Au TP3, tu as comparé le LoRA au **modèle de base guidé par un prompt**. Le
service sait faire les deux. Envoie le même trafic, mais servi par le modèle de
base et le prompt `prompts/exemples_train.txt` :

```
make trafic-prompt
```

Environ 2 minutes 30. 👀 **À regarder, dans Grafana** (courbes `prompt` contre
`lora`) :

| | LoRA (champion) | base + prompt |
|---|---|---|
| tokens lus par demande | ~30 | **~330** |
| KV cache par demande | ~7 Mo | **~73 Mo** |
| latence | ~2 s | **~4 s** |

Et dans le terminal, les réponses sont **moins bonnes** : intentions fausses,
voire du texte qui n'est pas une intention.

> **Le fine-tuning se paie une fois, à l'entraînement. Le prompt se paie à
> chaque demande :** il faut relire ses 300 tokens d'exemples à chaque fois,
> en temps et en mémoire. C'est un argument de plus, en production, pour le
> fine-tuning du TP3.

---

## 12. La dérive des données

Un modèle est entraîné sur un certain type de demandes. En production, les
utilisateurs finissent par demander **autre chose**. Simulons-le :

```
make trafic-derive
```

Ce trafic contient des demandes hors du domaine (commander une pizza, le solde
d'un compte, allumer la lumière), des phrases longues, et même de l'anglais.
Environ 1 minute 30.

👀 **À regarder, dans le terminal :** le modèle **répond quand même** à tout.
« Allume la lumière du salon » devient `alarm_set`, « commande-moi une pizza »
devient `cooking_recipe`. D'autres demandes reçoivent une intention **inventée**
(`poem`, `stock_query`…).

👀 **À regarder, ligne « La dérive des données » de Grafana :**

- **Dérive ?** passe à **OUI** (en rouge) ;
- **Mots inconnus** : environ **57 %** des mots n'ont jamais été vus à
  l'entraînement, contre **24 %** pour la référence (la validation) ;
- **Longueur des demandes** : environ **13 mots**, contre **6** pour la
  référence (le train) ;
- **Intentions prédites par le champion** : `hors_ontologie` passe en tête ;
- **Réponses hors ontologie** : le compteur monte.

**Pourquoi surveiller les entrées, et pas le score ?** En production, personne
ne fournit la bonne réponse : impossible de calculer `intent_acc`. On surveille
donc ce qu'on **peut** mesurer : les **entrées** (longueur, mots inconnus) et
les **prédictions** (intentions), comparées à une **référence** tirée des
données d'entraînement. Le tableau de bord ne dit pas « le modèle se trompe » :
il dit « **ce qu'on lui demande ne ressemble plus à ce qu'il a appris** ». Et
dans ce cas, il se trompe souvent **sans le dire**.

> **Question :** que faudrait-il faire, concrètement, quand « Dérive ? » passe à
> OUI ? Quelles étapes des parties 1 et 2 referais-tu ?

---

## 13. La boucle complète

Tu as parcouru toute la chaîne. Elle forme une **boucle** :

```
  surveiller (Grafana) ── dérive ! ──> collecter et étiqueter les nouvelles demandes
        ^                                         │
        │                                         v
  servir le champion <── promouvoir <── juger (porte) <── réentraîner (Régler)
```

Chaque outil a son rôle :

| Outil | Il répond à la question… |
|---|---|
| **Prefect** | comment le pipeline s'est-il déroulé ? (étapes, durées, échecs) |
| **MLflow** (expériences) | qu'a-t-on obtenu ? (réglages, scores, fichiers) |
| **MLflow** (registre) | quelle version livre-t-on ? (challenger, champion) |
| **RustFS** | où sont les fichiers ? |
| **Prometheus + Grafana** | comment se portent la machine et le service, maintenant ? |

## 14. À retenir

- Une plateforme MLOps est faite de **services définis comme du code**
  (`docker-compose.yml`, `monitoring/`), qui démarrent partout pareil.
- **Régler** se fait sur la validation, **juger** sur le test, et seul ce qui
  passe la porte entre dans le **registre**.
- **La machine propose (challenger), l'humain décide (champion).** Le service
  charge un **alias**, jamais un numéro écrit en dur.
- En service, on mesure la **performance** (latence, tokens/s, **KV cache**) et
  la **dérive** (entrées et prédictions comparées à une référence), car on n'a
  pas les bonnes réponses.
- Un prompt long coûte **à chaque demande** ; le fine-tuning coûte **une fois**.

---

## 15. Arrêter

- Le service : **Ctrl+C** dans son terminal.
- La plateforme : `make clean`. Tes runs, tes versions et tes tableaux de bord
  sont **conservés**.
- Tout effacer (runs, versions, fichiers, mesures) : `docker compose down -v`.

---

## 16. Dépannage

- **`make setup` : port déjà utilisé** (3000, 4200, 5000, 9000, 9001 ou 9090).
  Une plateforme d'un autre TP tourne sans doute encore : `make clean` dans son
  dossier, ou `docker ps` pour la trouver.
- **`tp4-mlflow` redémarre en boucle.** Il installe `boto3` au démarrage, ce qui
  demande Internet. Regarde `docker logs tp4-mlflow`.
- **Page « Something went wrong » dans MLflow.** Clique sur **Model training**
  en haut à gauche, puis rouvre la page.
- **Une fenêtre « Join the Prefect Community » cache la page.** Clique sur
  **Skip**.
- **L'entraînement s'arrête net (`Killed`) ou la machine rame.** Mémoire
  insuffisante. Arrête le service s'il tourne (**Ctrl+C**), ferme les
  programmes lourds (navigateur avec beaucoup d'onglets), puis relance.
- **`make juger` : « Aucun run mesuré sur la validation ».** Lance d'abord
  `make run`, et attends qu'il se termine.
- **`make servir` : « Aucune version ne porte l'alias champion ».** Fais la
  partie 2 jusqu'au bout : `make juger`, puis `make promouvoir V=1`.
- **`make trafic` : « Service injoignable ».** Lance `make servir` dans un autre
  terminal, et attends `Service prêt`.
- **Prometheus : `service-nlu` reste DOWN alors que le service tourne.** Un
  pare-feu bloque peut-être Docker vers ta machine (port 8000). Sous Linux, avec
  `ufw` : `sudo ufw allow from 172.16.0.0/12 to any port 8000`.
- **Grafana : « No data » ou « pas de trafic ».** Les courbes portent sur la
  **dernière minute** : elles se vident quand le trafic s'arrête. Relance
  `make trafic`, et vérifie que `service-nlu` est UP dans Prometheus.
- **Le service sert l'ancienne version après `make promouvoir`.** Il ne lit le
  registre qu'au démarrage : arrête-le (**Ctrl+C**) et relance `make servir`.
