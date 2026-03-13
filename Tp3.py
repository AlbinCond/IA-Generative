#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TP 3 — Recherche sémantique avec embeddings (Ollama)

But : comprendre les embeddings et construire un mini moteur de recherche.

Usage:
    python Tp3.py

Le script :
  1) charge les documents depuis Json/documents.json
  2) calcule (ou recharge) les embeddings des documents
  3) demande une requête utilisateur
  4) calcule un embedding pour la requête
  5) trie les documents par similarité cosinus (Top-k)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ollama_wrapper_iut import OllamaWrapper, OllamaConnectionError


def load_documents(doc_path: Path) -> List[Dict[str, Any]]:
    with open(doc_path, "r", encoding="utf-8") as f:
        return json.load(f)


def cosine_similarity(a: List[float], b: List[float]) -> float:
    """Cosine similarity between two vectors."""
    if len(a) != len(b):
        raise ValueError("Les vecteurs doivent avoir la même longueur")

    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b):
        dot += x * y
        norm_a += x * x
        norm_b += y * y

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


def compute_document_embeddings(
    wrapper: OllamaWrapper,
    model: str,
    documents: List[Dict[str, Any]],
    cache_path: Optional[Path] = None,
) -> Dict[int, List[float]]:
    """Compute or load embeddings for each document.

    Returns a dict mapping document id -> embedding vector.
    """

    if cache_path and cache_path.exists():
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            # Convert keys back to int
            return {int(k): v for k, v in cached.items()}
        except Exception:
            pass

    embeddings: Dict[int, List[float]] = {}
    for doc in documents:
        doc_id = int(doc["id"])
        content = doc.get("content", "")
        emb = wrapper.embed(model=model, text=content)
        embeddings[doc_id] = emb

    if cache_path is not None:
        try:
            # JSON keys must be strings.
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump({str(k): v for k, v in embeddings.items()}, f, indent=2, ensure_ascii=False)
        except Exception:
            pass

    return embeddings


def find_top_k(
    query_emb: List[float],
    doc_embeddings: Dict[int, List[float]],
    docs: Dict[int, Dict[str, Any]],
    k: int = 5,
) -> List[Tuple[float, Dict[str, Any]]]:
    scores: List[Tuple[float, Dict[str, Any]]] = []
    for doc_id, emb in doc_embeddings.items():
        score = cosine_similarity(query_emb, emb)
        scores.append((score, docs[doc_id]))

    scores.sort(key=lambda x: x[0], reverse=True)
    return scores[:k]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mini-moteur de recherche sémantique (embeddings)")
    parser.add_argument("--query", "-q", type=str, default=None, help="Requête utilisateur (si absente, le script demandera une saisie)")
    parser.add_argument("--top", "-k", type=int, default=5, help="Nombre de résultats à afficher")
    parser.add_argument("--recompute", action="store_true", help="Forcer le recalcul des embeddings, en ignorant le cache")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    root = Path(__file__).parent
    doc_path = root / "Json" / "documents.json"
    cache_path = root / "Json" / "embeddings_cache.json"

    if not doc_path.exists():
        print(f"Fichier de documents introuvable: {doc_path}")
        return

    documents = load_documents(doc_path)
    docs_by_id = {int(d["id"]): d for d in documents}

    wrapper = OllamaWrapper(base_url="http://10.22.28.190:11434", timeout_s=60)

    if not wrapper.is_server_running():
        print("Erreur: le serveur Ollama n'est pas accessible. Démarre le serveur Ollama.")
        return

    model = "nomic-embed-text:v1.5"
    print(f"Calcul des embeddings (modèle {model})...\n")

    try:
        doc_embeddings = compute_document_embeddings(
            wrapper,
            model,
            documents,
            cache_path=None if args.recompute else cache_path,
        )
    except OllamaConnectionError as e:
        print(f"Erreur de connexion à Ollama lors du calcul des embeddings: {e}")
        return

    # Requête via argument ou interaction utilisateur
    if args.query:
        query = args.query.strip()
    else:
        try:
            query = input("Requête (français) > ").strip()
        except KeyboardInterrupt:
            print("\nInterruption clavier détectée, arrêt.")
            return

    if not query:
        print("Requête vide—arrêt.")
        return

    query_emb = wrapper.embed(model=model, text=query)

    top = find_top_k(query_emb, doc_embeddings, docs_by_id, k=args.top)

    print("\nRésultats (top 5) :\n")
    for score, doc in top:
        print(f"[{score:.4f}] {doc['id']} - {doc['title']}")
        print(f"    {doc['content'][:120]}{'...' if len(doc['content'])>120 else ''}\n")


if __name__ == "__main__":
    main()
