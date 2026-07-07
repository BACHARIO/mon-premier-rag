"""
Corpus de test.

Pourquoi des phrases absurdes ? Parce qu'elles n'existent nulle part sur
Internet : le LLM ne peut donc PAS les connaître par cœur. Si le système
répond juste, c'est forcément grâce au retrieval, jamais grâce à la mémoire
du modèle. C'est le meilleur moyen de vérifier qu'un RAG fonctionne
vraiment, sans tricher.
"""

CORPUS = [
    "Le chat bleu de Bob s'appelle Henri.",
    "La voiture volante de Marie est peinte en violet à pois jaunes.",
    "Le poisson rouge de Julien sait réciter l'alphabet à l'envers.",
    "La maison de Sophie est construite entièrement en fromage suisse.",
    "Le chien de Paul mesure exactement trois mètres de haut.",
    "La grand-mère de Léa collectionne les cailloux qui chantent.",
    "Le vélo de Karim vole uniquement les jours de pleine lune.",
    "Le perroquet de Nadia ne parle qu'en alexandrins.",
    "L'ordinateur de Théo fonctionne à l'énergie des rêves.",
    "Le jardin de Chloé pousse à l'envers, des fleurs vers les racines.",
]
