## BUT 3 INFO, IUTLCO
# TP 3 — Recherche sémantique avec des embeddings (Ollama)

---
**Auteur :** Rémi COZOT - remi.cozot@univ-littoral.fr
**version :** Janvier 2026 

---


## Objectif
Comprendre le rôle des *embeddings* (texte → vecteur) et construire un mini moteur de recherche sémantique. Contrairement aux TPs précédents, on ne génère pas de texte : **on compare des vecteurs**.

## Contexte
Vous disposez d’un corpus de documents textuels hétérogènes (notes, comptes rendus, annonces, messages). L’utilisateur saisit une requête en langage naturel.Votre programme renvoie les documents les plus proches sémantiquement.

## Contraintes
- Ollama est disponible en local.
- Vous devez utiliser un modèle d’embeddings via l’API (ex : `nomic-embed-text`).
- Interdiction d’utiliser un LLM génératif pour "deviner" les résultats.
- La comparaison doit être mathématique : similarité cosinus.

## Données
Un fichier `./data/documents.json` contient une liste de documents :
- id (int)
- title (str)
- content (str)

## Travail demandé
1. Charger les documents depuis `documents.json`.
2. Calculer un embedding pour chaque document (à partir de `content`).
3. Implémenter la similarité cosinus.
4. Pour une requête utilisateur :
   - calculer l’embedding de la requête
   - calculer la similarité avec chaque document
   - trier et afficher le Top-k résultats (k=5)
5. Analyse critique (dans un court texte) :
   - exemples où la recherche fonctionne bien
   - exemples où elle échoue ou retourne des résultats surprenants
   - comparaison avec une recherche par mots-clés

## Bonus (optionnel)
- Mettre en cache les embeddings des documents (fichier JSON) pour éviter de recalculer à chaque exécution.
- Ajouter un mode "mots-clés" (TF simple) et comparer avec la recherche sémantique.
