import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

def analyze_papers(papers: list[dict], model_name: str = "all-MiniLM-L6-v2") -> dict[str, np.ndarray]:
    # Tokeniza y genera embeddings de los resumenes y conclusiones por separado
    # Devuleve los embeddings sin procesar, las matrices de similitud de secciones y la matriz promedio

    model = SentenceTransformer(model_name, token=False)

    abstract_embeddings = model.encode([p["abstract"] for p in papers])
    conclusion_embeddings = model.encode([p["conclusion"] for p in papers])

    sim_abstracts = cosine_similarity(abstract_embeddings)
    sim_conclusions = cosine_similarity(conclusion_embeddings)
    avg_similarity = (sim_abstracts + sim_conclusions) / 2.0

    return {
        "abstract_embeddings": abstract_embeddings,
        "conclusion_embeddings": conclusion_embeddings,
        "sim_abstracts": sim_abstracts,
        "sim_conclusions": sim_conclusions,
        "avg_similarity": avg_similarity,
    }