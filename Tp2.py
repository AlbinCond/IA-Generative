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

# Fonction qui charge une image et retourne une description textuelle de celle-ci
def load_image(filepath: str) -> str:
    with open(filepath, 'rb') as f:
        image_bytes = f.read()
    return image_bytes

def interpret_image(wrapper: OllamaWrapper, model: str, image_bytes: bytes) -> tuple[str, OllamaGenerateResult]:
    """
    Interprète une image en utilisant un LLM via le wrapper.
    
    Retourne un tuple (description, résultat_complet) où :
    - description est une description textuelle de l'image
    - résultat_complet est l'objet OllamaGenerateResult du wrapper
    """
    
    system_prompt = """Tu es un expert en interprétation d'images. 
    Tu vas devoir analyser une image et me donner 3 informations clés à son sujet.
    Tu vas d'abord me donner une description générale de l'image, puis tu me donneras une interprétation de ce qui se passe sur l'image et enfin une critique de l'image.
    Dit moi aussi si l'image correspond plus a un Homme ou une Femme.
    """
    
    prompt = """Interprète cette image."""
    
    # Utilise la méthode generate_with_image du wrapper directement
    result: OllamaGenerateResult = wrapper.generate_with_image(
        model=model,
        prompt=prompt,
        image=image_bytes,
        image_mime_hint="image/jpeg",
        system=system_prompt,
        options={"temperature": 0.1}  # Basse température pour une réponse plus déterministe
    )

    # Si la réponse est vide, on renvoie un message clair plutôt que rien.
    response = result.response.strip()
    if not response:
        response = "(Le modèle n'a rien renvoyé.)"

    return response, result

def main():
    list_of_image = [
        "Image/bureau_01.png",
        "Image/bureau_02.png",
        "Image/vacances_01.png",
        "Image/vacances_02.png"]
    
    # Initialise le wrapper Ollama
    wrapper = OllamaWrapper(base_url="http://10.22.28.190:11434", timeout_s=60)
    
    # Vérifie si le serveur Ollama est accessible
    if not wrapper.is_server_running():
        print("Erreur: Le serveur Ollama n'est pas accessible à l'adresse http://10.22.28.190:11434")
        print("Vérifiez que Ollama est installé et que le serveur est démarré.")
        return
    
    # Variable contenant le nom du modèle à utiliser
    model_to_use: str = "qwen2.5vl:7b"
    for image_path in list_of_image:
        # Charge l'image (fichier existant dans le dossier Image)
        image_file = Path(__file__).parent / image_path
        
        try:
            interpret_image_result, llm_result = interpret_image(wrapper, model_to_use, load_image(image_file))
        except OllamaConnectionError as e:
            print(f"Erreur de connexion à Ollama: {e}")
            continue
        
        print("\n" + "=" * 80)
        print(f"Résultat pour l'image {image_path} :")
        print(interpret_image_result)
        print("=" * 80 + "\n")
        
    
if __name__ == "__main__":
    main()