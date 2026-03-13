## BUT 3 INFO, IUTLCO
# TP 1 — Analyse et classification de textes avec un LLM

---
**Auteur :** Rémi COZOT - remi.cozot@univ-littoral.fr
**version :** Janvier 2026 

---

## Objectif
L’objectif de ce TP est d’utiliser un modèle de langage (LLM) pour analyser des textes réalistes et simuler des tâches de classification et d’extraction d’information.

## Contexte
Vous disposez d’un ensemble d’emails fictifs représentant différents usages :
- emails personnels
- demandes de rendez-vous
- propositions commerciales (devis)

Vous devez analyser ces emails à l’aide d’un LLM.

## Contraintes
- Ollama est disponible localement sur le réseau de l'IUT
- Vous devez utiliser (et modifier) le wrapper : `OllamaWrapper.py` (Le wrapper est partiellement détaillé dans le polycopié)
- Vous devez utiliser un LLM via `/api/generate`
- **Aucune règle heuristique (if/else) n’est autorisée**
