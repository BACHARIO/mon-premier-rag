"""
Brique 1 — Base vectorielle persistante.

Comportement attendu par le TP :
- si une base existe déjà sur disque -> on la recharge
- sinon, si on fournit des chunks -> on la crée
- sinon -> erreur explicite

Le détail malin : le nom du modèle d'embedding utilisé est stocké dans les
métadonnées de la collection ChromaDB elle-même, au moment de la création.
Au rechargement, on relit CETTE métadonnée plutôt que la valeur (peut-être
différente) présente dans config.py.

Pourquoi c'est important : si on changeait un jour EMBEDDING_MODEL_NAME dans
config.py sans cette astuce, la base rechargerait un modèle différent de
celui qui a servi à encoder les chunks stockés. Les nouveaux vecteurs de
requête ne vivraient plus dans le même espace vectoriel que les vecteurs
stockés : les similarités calculées seraient silencieusement fausses,
sans qu'aucune erreur ne soit levée. Un bug qui donnerait des résultats de
recherche mauvais ou aléatoires, très difficile à diagnostiquer car rien ne
plante.
"""

import os
import chromadb
from sentence_transformers import SentenceTransformer

from config import VECTOR_DB_PATH, COLLECTION_NAME, EMBEDDING_MODEL_NAME


class VectorDB:
    def __init__(self, chunks=None, sources=None):
        self.client = chromadb.PersistentClient(path=VECTOR_DB_PATH)

        existing_collections = [c.name for c in self.client.list_collections()]
        base_exists = COLLECTION_NAME in existing_collections

        if base_exists:
            self._load_existing()
        elif chunks:
            self._create_new(chunks, sources)
        else:
            raise ValueError(
                "Aucune base existante trouvée et aucun chunk fourni pour en créer une. "
                "Fournis des chunks à VectorDB(chunks=...) pour initialiser la base."
            )

    def _create_new(self, chunks, sources=None):
        print("Aucune base trouvée : création d'une nouvelle base vectorielle...")

        self.embedding_model_name = EMBEDDING_MODEL_NAME
        self.embedding_model = SentenceTransformer(self.embedding_model_name)

        # On stocke le nom du modèle dans les métadonnées de LA COLLECTION,
        # pas seulement dans la config, pour pouvoir le relire fidèlement
        # au rechargement.
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"embedding_model": self.embedding_model_name},
        )

        if sources is None:
            sources = ["corpus"] * len(chunks)

        embeddings = self.embedding_model.encode(
            chunks,
            batch_size=32,
            normalize_embeddings=True,  # essentiel pour une similarité cosinus correcte
            show_progress_bar=True,
        )

        ids = [f"chunk_{i}" for i in range(len(chunks))]
        metadatas = [{"source": src} for src in sources]

        self.collection.add(
            ids=ids,
            documents=chunks,
            embeddings=embeddings.tolist(),
            metadatas=metadatas,
        )

        print(f"Base créée avec {len(chunks)} chunks.")

    def _load_existing(self):
        print("Base existante trouvée : rechargement...")

        self.collection = self.client.get_collection(name=COLLECTION_NAME)

        # On relit le modèle depuis les métadonnées de la collection,
        # pas depuis config.py : c'est la garantie de cohérence.
        stored_metadata = self.collection.metadata or {}
        self.embedding_model_name = stored_metadata.get(
            "embedding_model", EMBEDDING_MODEL_NAME
        )
        self.embedding_model = SentenceTransformer(self.embedding_model_name)

        print(f"Base rechargée ({self.collection.count()} chunks, "
              f"modèle : {self.embedding_model_name}).")

    def encode(self, text):
        """Encode un texte avec le même modèle que celui utilisé pour l'index."""
        return self.embedding_model.encode(
            [text], normalize_embeddings=True
        )[0].tolist()

    def retrieve(self, question, n=3):
        """Retourne les n chunks les plus proches de la question."""
        query_embedding = self.encode(question)

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n,
        )

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        return [
            {"text": doc, "source": meta.get("source"), "distance": dist}
            for doc, meta, dist in zip(documents, metadatas, distances)
        ]


if __name__ == "__main__":
    # Test rapide en ligne de commande : `python vectordb.py`
    from data.corpus import CORPUS

    db = VectorDB(chunks=CORPUS)

    test_questions = [
        "Quelle est la couleur du chat de Bob ?",
        "Que sait faire le poisson de Julien ?",
        "En quoi est construite la maison de Sophie ?",
        "Quelle est la capitale du Japon ?",
        "Que fait le vélo de Karim les soirs de pleine lune ?",
    ]

    for q in test_questions:
        print(f"\nQ: {q}")
        for r in db.retrieve(q, n=2):
            print(f"  -> ({r['distance']:.3f}) {r['text']}")
