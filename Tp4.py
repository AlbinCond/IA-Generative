#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TP 4 — RAG : LLM + mémoire externe (embeddings)

But : construire un assistant qui répond à des questions en s'appuyant uniquement sur un
corpus de documents, en utilisant :
  - embeddings pour la recherche sémantique (retrieval)
  - génération (LLM) conditionnée par les documents récupérés

Usage :
    python Tp4.py --query "Quel est ..."  # mode interactif
    python Tp4.py --compare --query "..."  # comparaison LLM seul vs RAG

Le script :
  1) charge les documents (Json/documents.json)
  2) calcule / charge les embeddings (Json/embeddings_cache.json)
  3) pour chaque requête :
     - calcule l'embedding de la requête
     - récupère les Top-k documents par similarité
     - construit un prompt RAG structuré
     - appelle le LLM via /api/generate
  4) (optionnel) compare la réponse RAG vs LLM seul

Le système doit citer explicitement les documents utilisés.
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


def build_rag_prompt(question: str, top_docs: List[Tuple[float, Dict[str, Any]]]) -> str:
    """Construit un prompt RAG structuré contenant les documents et la question."""

    prompt_lines: List[str] = []
    prompt_lines.append(
        """Tu es un assistant qui répond uniquement à partir des documents fournis. "
        "Si la réponse ne se trouve pas dans ces documents, répond "Je ne peux pas répondre avec les documents fournis." """
    )
    prompt_lines.append("")
    prompt_lines.append("Documents :")

    for score, doc in top_docs:
        prompt_lines.append(f"[Doc {doc['id']}] Titre : {doc.get('title','')}")
        prompt_lines.append(f"Contenu : {doc.get('content','')}")
        prompt_lines.append(f"(score similarité ≈ {score:.4f})")
        prompt_lines.append("")

    prompt_lines.append("Question :")
    prompt_lines.append(question)

    prompt_lines.append("")
    prompt_lines.append(
        "Réponds de manière claire et structurée. "
        "A la fin, indique explicitement les documents utilisés sous la forme [Doc X]."
    )

    return "\n".join(prompt_lines)


def generate_answer(
    wrapper: OllamaWrapper,
    model: str,
    prompt: str,
    system: Optional[str] = None,
) -> str:
    result = wrapper.generate_text(model=model, prompt=prompt, system=system, options={"temperature": 0.1})
    return result.response.strip()


def run_rag(
    wrapper: OllamaWrapper,
    question: str,
    docs_by_id: Dict[int, Dict[str, Any]],
    doc_embeddings: Dict[int, List[float]],
    top_k: int,
    rag_model: str,
    embed_model: str,
    score_threshold: float,
) -> Tuple[str, List[Tuple[float, Dict[str, Any]]]]:
    """Exécute le pipeline RAG et retourne la réponse + les documents utilisés."""

    query_emb = wrapper.embed(model=embed_model, text=question)
    top_docs = find_top_k(query_emb, doc_embeddings, docs_by_id, k=top_k)

    if score_threshold is not None and top_docs and top_docs[0][0] < score_threshold:
        return (
            "Je ne peux pas répondre avec les documents fournis (aucun document suffisamment pertinent).",
            top_docs,
        )

    prompt = build_rag_prompt(question, top_docs)
    answer = generate_answer(wrapper, rag_model, prompt)

    return answer, top_docs


def run_llm_only(
    wrapper: OllamaWrapper,
    question: str,
    model: str,
) -> str:
    """Pose la question au LLM sans documents."""
    system = (
        "Tu es un assistant. Réponds clairement à la question. "
        "Ne cite aucune source et ne fais pas de suppositions hors sujet."
    )
    prompt = f"Question :\n{question}"
    return generate_answer(wrapper, model, prompt, system=system)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TP4 - RAG : recherche de documents + génération via Ollama")
    parser.add_argument("--query", "-q", type=str, default=None, help="Requête utilisateur (si absente, le script demandera une saisie)")
    parser.add_argument("--top", "-k", type=int, default=3, help="Nombre de documents à récupérer")
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Comparer un LLM seul (sans documents) avec le pipeline RAG",
    )
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Forcer le recalcul des embeddings, en ignorant le cache",
    )
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=0.25,
        help="Seuil de similarité (cosinus) en dessous duquel on refuse de répondre",
    )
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
        print("Erreur : le serveur Ollama n'est pas accessible. Démarre le serveur Ollama.")
        return

    embed_model = "nomic-embed-text:v1.5"
    rag_model = "qwen2:latest"
    llm_model = rag_model

    try:
        doc_embeddings = compute_document_embeddings(
            wrapper,
            embed_model,
            documents,
            cache_path=None if args.recompute else cache_path,
        )
    except OllamaConnectionError as e:
        print(f"Erreur de connexion à Ollama lors du calcul des embeddings : {e}")
        return

    if args.query:
        question = args.query.strip()
    else:
        try:
            question = input("Question (français) > ").strip()
        except KeyboardInterrupt:
            print("\nInterruption clavier détectée, arrêt.")
            return

    if not question:
        print("Question vide — arrêt.")
        return

    if args.compare:
        print("\n=== LLM seul (sans documents) ===\n")
        llm_only_answer = run_llm_only(wrapper, question, llm_model)
        print(llm_only_answer)
        print("\n=== Pipeline RAG (documents fournis) ===\n")

    rag_answer, top_docs = run_rag(
        wrapper,
        question,
        docs_by_id,
        doc_embeddings,
        top_k=args.top,
        rag_model=rag_model,
        embed_model=embed_model,
        score_threshold=args.score_threshold,
    )

    print(rag_answer)

    print("\nDocuments utilisés (top k) :")
    for score, doc in top_docs:
        print(f" - [Doc {doc['id']}] (score {score:.4f}) {doc.get('title','')}")


if __name__ == "__main__":
    main()
