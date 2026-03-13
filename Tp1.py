#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TP 1 — Analyse et classification de textes avec un LLM
BUT 3 INFO, IUTLCO
Auteur : Rémi COZOT

Objective: Utiliser un LLM pour classifier des emails en 3 catégories :
- emails personnels
- demandes de rendez-vous
- propositions commerciales (devis)

Sans aucune règle heuristique.
"""

import json
from pathlib import Path
from ollama_wrapper_iut import (
    OllamaWrapper,
    OllamaConnectionError,
    OllamaError,
    OllamaResponseError,
    OllamaGenerateResult,
    OllamaModelInfo,
)


def load_emails(filepath: str) -> list[dict]:
    """Charge les emails depuis un fichier JSON."""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def classify_email(wrapper: OllamaWrapper, model: str, email_content: str) -> tuple[str, OllamaGenerateResult]:
    """
    Classifie un email en utilisant un LLM via le wrapper.
    
    Retourne un tuple (catégorie, résultat_complet) où :
    - catégorie est l'une de : "personnel", "rendez-vous", "commercial"
    - résultat_complet est l'objet OllamaGenerateResult du wrapper
    """
    
    system_prompt = """Tu es un expert en classification d'emails. 
    
Ton objectif est de classer des emails dans l'une des 3 catégories suivantes:
1. "personnel": emails amicaux, informels, entre connaissances
2. "rendez-vous": emails demandant ou proposant un rendez-vous/meeting
3. "commercial": propositions commerciales, devis, offres de service

Analyse l'email fourni et décide de sa catégorie en répondant UNIQUEMENT par 
le mot de la catégorie ("personnel", "rendez-vous", ou "commercial"), 
sans explication supplémentaire.Ne réponds que par le mot de la catégorie, même si tu as des doutes."""

    prompt = f"""Classifie cet email:

{email_content}"""
    
    # Utilise la méthode generate_text du wrapper directement
    result: OllamaGenerateResult = wrapper.generate_text(
        model=model,
        prompt=prompt,
        system=system_prompt,
        options={"temperature": 0.1}  # Basse température pour une réponse plus déterministe
    )
    
    # Nettoie la réponse : extrait et normalise
    category = result.response.strip().lower()
    
    return category, result


def main():
    """Fonction principale."""
    
    # Initialise le wrapper Ollama
    wrapper = OllamaWrapper(base_url="http://10.22.28.190:11434", timeout_s=60)
    
    # Variable contenant le nom du modèle à utiliser
    model_to_use: str = "qwen2:latest"
    
    # Charge les emails
    email_file = Path(__file__).parent / "Json/emails.json"
    
    if not email_file.exists():
        print(f"Fichier non trouvé: {email_file}")
        return
    
    emails: list[dict] = load_emails(str(email_file))
    
    # Classifie les emails
    print("\n" + "=" * 80)
    print("CLASSIFICATION DES EMAILS")
    print("=" * 80 + "\n")
    
    classifications: list[dict] = []
    
    for email in emails:
        email_id = email.get("id", "?")
        content = email.get("content", "")
        
        print("-" * 80 + "\n")
        print(f"Analyse de l'email {email_id}...")
        
        category, llm_result = classify_email(wrapper, model_to_use, content)
        
        classifications.append({
            "id": email_id,
            "category": category,
            "content_preview": content[:100] + "..." if len(content) > 100 else content,
            "model": llm_result.model,
            "eval_count": llm_result.eval_count,
        })
        
        print(f"  → Catégorie: {category}")
        print(f"  → Nombre d'évaluations: {llm_result.eval_count}")

if __name__ == "__main__":
    main()
