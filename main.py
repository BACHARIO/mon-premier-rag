"""
Point d'entrée : pose des questions au RAG en ligne de commande.
"""

from rag import RAG
from data.corpus import CORPUS


def main():
    rag = RAG(chunks=CORPUS)

    print("Mon premier RAG — tape 'quit' pour sortir.\n")
    while True:
        question = input("Question > ").strip()
        if question.lower() in ("quit", "exit"):
            break
        if not question:
            continue
        answer = rag.answer_question(question)
        print(f"Réponse : {answer}\n")


if __name__ == "__main__":
    main()
