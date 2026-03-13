## BUT 3 INFO, IUTLCO
# TP 4 — RAG : LLM + mémoire externe

---
**Auteur :** Rémi COZOT - remi.cozot@univ-littoral.fr
**version :** Janvier 2026 

---




## Objectif
L’objectif de ce TP est de comprendre et implémenter une architecture **RAG (Retrieval-Augmented Generation)**, qui combine :
- une recherche sémantique dans un corpus de documents
- un modèle de langage génératif (LLM)

Le système doit produire des réponses **basées sur des documents fournis**, et non uniquement sur les connaissances internes du modèle.

---

## Contexte
Dans les TPs précédents :
- TP 1 : vous avez utilisé un LLM pour analyser du texte
- TP 2 : vous avez utilisé un modèle Vision-Language
- TP 3 : vous avez implémenté une recherche sémantique avec des embeddings

Dans ce TP, vous allez **assembler ces briques** pour construire un assistant capable de répondre à des questions **à partir d’un corpus documentaire**.

---

## Définition (rappel)
Un RAG (*Retrieval-Augmented Generation*) est une architecture dans laquelle :
1. une question utilisateur est transformée en embedding
2. les documents les plus proches sémantiquement sont récupérés
3. ces documents sont injectés dans le prompt d’un LLM
4. le LLM génère une réponse **conditionnée par ces documents**

---

## Données
Vous disposez du même corpus que dans le TP 3 :
- `./data/documents.json`
- `./data/embeddings_cache.json` (optionnel)

Chaque document contient :
- un identifiant
- un titre
- un contenu textuel

---

## Contraintes
- Ollama est disponible en local
- Vous devez utiliser :
  - `/api/embed` pour la recherche
  - `/api/generate` pour la génération
- Interdiction d’utiliser un LLM seul sans documents
- Le système doit **citer les documents utilisés**

---

## Travail demandé

### 1️ - Recherche des documents pertinents (Retrieval)

- Reprendre votre code du TP 3
- Pour une question utilisateur :
  - calculer l’embedding de la question
  - récupérer les **Top-k documents** (k = 3 ou 5)

---

### 2️ - Construction du prompt RAG

Construire un prompt structuré contenant :
- une instruction claire pour le LLM
- la liste des documents récupérés
- la question utilisateur

Exemple de structure (indicative) :

```
Tu es un assistant qui répond uniquement à partir des documents fournis.

Documents :
[1] Titre : ...
Contenu : ...

[2] Titre : ...
Contenu : ...

Question :
...
```

---

### 3️ -  Génération de la réponse

- Appeler le LLM avec `/api/generate`
- Générer une réponse :
  - claire
  - structurée
  - basée uniquement sur les documents

---

### 4️ - Justification des réponses

- La réponse doit :
  - mentionner explicitement les documents utilisés
  - ou inclure des références du type [Doc 3], [Doc 7]

---

### 5️ - Comparaison avec un LLM sans RAG

Pour au moins **3 questions** :
- poser la question :
  - à un LLM seul
  - puis au système RAG
- comparer :
  - précision
  - hallucinations
  - capacité à citer les sources

---

## Questions d’analyse critique (obligatoires)

Dans un court texte (10–15 lignes) :

1. En quoi le RAG réduit-il les hallucinations ?
2. Quelles sont les limites du RAG ?
3. Que se passe-t-il si les documents sont incomplets ou contradictoires ?
4. Quel est le rôle des embeddings dans la qualité finale des réponses ?

---

## Bonus (optionnels)

- Ajouter un **score de confiance** basé sur la similarité
- Limiter la réponse du LLM à ce qui est explicitement présent dans les documents
- Implémenter un **mode “pas de réponse possible”** si aucun document n’est pertinent

---

## Livrables attendus

- Code Python fonctionnel
- Un README expliquant l’architecture RAG
- Quelques exemples de questions / réponses commentées
- Analyse critique

---

## Critères d’évaluation

- Fonctionnalité du pipeline RAG
- Qualité du prompt
- Bonne utilisation des embeddings
- Clarté du code
- Pertinence de l’analyse critique

---

## Message clé à retenir

> Un RAG ne rend pas un LLM plus intelligent,  
> il lui donne **un contexte contrôlé**.

