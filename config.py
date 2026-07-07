"""
Module de configuration centrale.

Pourquoi un fichier dédié plutôt que des chaînes en dur dans chaque classe ?
Parce que si on change de modèle d'embedding ou de LLM, on ne veut modifier
qu'UN SEUL endroit, pas fouiller tout le code.
"""

# Modèle d'embedding : multilingue, léger, suffisant pour ce mini-projet.
EMBEDDING_MODEL_NAME = "distiluse-base-multilingual-cased-v2"

# Modèle de génération (Groq).
LLM_MODEL_NAME = "llama-3.3-70b-versatile"

# Modèle de modération (famille "safeguard" de Groq).
MODERATOR_MODEL_NAME = "meta-llama/llama-guard-4-12b"

# Emplacement de la base vectorielle persistée sur disque.
VECTOR_DB_PATH = "./chroma_db"

# Nom de la collection ChromaDB.
COLLECTION_NAME = "mon_premier_rag"

# Nombre de chunks à récupérer par question.
TOP_K = 3
