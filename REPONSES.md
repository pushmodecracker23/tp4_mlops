# TP4 — Réponses aux questions

## Chapitre 4 — Retrouver le résultat partout

> Le modèle Qwen3-0.6B pèse 1,5 Go. Pourquoi le fichier appris ne pèse-t-il que
> 4,4 Mio ? Qu'est-ce que MLflow garde, et qu'est-ce que RustFS garde ?

Avec LoRA, les poids de base sont gelés : on n'entraîne que de petites matrices
greffées sur `q_proj` et `v_proj`, soit 1 146 880 paramètres sur 597 millions
(0,19 %). À 4 octets par paramètre (float32), cela fait environ 4,4 Mio.
`adapter_model.safetensors` ne contient que ce patch : pour s'en servir, il faut
le greffer sur le modèle de base, qui n'est pas recopié.

- **MLflow** garde la description du run : réglages, scores, tags, identifiant,
  et l'adresse des fichiers (ainsi que le registre : versions et alias).
- **RustFS** garde les fichiers eux-mêmes : le dossier `lora_adapter` et les
  prédictions.

## Chapitre 7 — Promouvoir le champion

> Pourquoi le service charge-t-il « le champion » et non « la version 1 » ? Que
> faut-il faire pour servir une autre version ?

« Champion » est un alias, une étiquette qu'on peut déplacer d'une version à
l'autre. Le service demande au registre quelle version la porte : on change donc
de modèle, ou on revient en arrière, sans toucher au code. Avec « version 1 »
écrit en dur, il faudrait modifier le code à chaque livraison.

Pour servir une autre version : `make promouvoir V=<version>`, puis arrêter le
service (Ctrl+C) et relancer `make servir`, car il ne lit le registre qu'au
démarrage.

## Chapitre 12 — La dérive des données

> Que faudrait-il faire, concrètement, quand « Dérive ? » passe à OUI ? Quelles
> étapes des parties 1 et 2 referais-tu ?

1. Regarder les demandes reçues, pour savoir si la dérive est durable et si ces
   nouveaux sujets doivent être pris en charge.
2. Si oui, collecter ces demandes et les étiqueter, en ajoutant les intentions
   qui manquent à l'ontologie. Les répartir entre train, validation et test sans
   phrase commune : le test doit lui aussi représenter les nouvelles demandes.
3. Refaire la partie 1 : `make run`, avec plusieurs réglages comparés sur la
   validation.
4. Refaire la partie 2 : `make juger`, puis, si la porte passe, `make registre`
   et `make promouvoir V=<nouvelle version>`.
5. Relancer `make servir` et vérifier dans Grafana que « Dérive ? » repasse à
   NON. La référence est recalculée à partir des nouvelles données au démarrage.

Réentraîner sur les mêmes données ne servirait à rien : le modèle n'aurait
toujours pas vu ces demandes.
