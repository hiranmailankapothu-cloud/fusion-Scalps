from pathlib import Path

from sentence_transformers import SentenceTransformer
import faiss


# ---------------------------------------
# PATHS
# ---------------------------------------

BASE_DIR = Path(__file__).resolve().parent
KNOWLEDGE_BASE_DIR = BASE_DIR / "knowledge_base"


# ---------------------------------------
# EMBEDDING MODEL
# ---------------------------------------

print("Loading embedding model...")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

print("Embedding model loaded.")


# ---------------------------------------
# LOAD DOCUMENTS
# ---------------------------------------

documents = []

for file_path in KNOWLEDGE_BASE_DIR.glob("*.txt"):

    disease_name = file_path.stem

    text = file_path.read_text(
        encoding="utf-8"
    )

    documents.append({
        "disease": disease_name,
        "text": text
    })


print("Documents loaded:", len(documents))


# ---------------------------------------
# CREATE CHUNKS
# ---------------------------------------

chunks = []

for document in documents:

    disease = document["disease"]
    text = document["text"]

    paragraphs = text.split("\n\n")

    for paragraph in paragraphs:

        paragraph = paragraph.strip()

        if paragraph:

            chunks.append({
                "disease": disease,
                "text": paragraph
            })


print("Chunks created:", len(chunks))


# ---------------------------------------
# CREATE DISEASE-SPECIFIC INDEXES
# ---------------------------------------

disease_indexes = {}


for disease in set(
    chunk["disease"]
    for chunk in chunks
):

    disease_chunks = [
        chunk
        for chunk in chunks
        if chunk["disease"] == disease
    ]

    texts = [
        chunk["text"]
        for chunk in disease_chunks
    ]

    embeddings = embedding_model.encode(
        texts,
        convert_to_numpy=True
    )

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(
        embeddings.astype("float32")
    )

    disease_indexes[disease] = {
        "index": index,
        "chunks": disease_chunks
    }


print("Disease-specific FAISS indexes created.")

for disease, data in disease_indexes.items():

    print(
        disease,
        "->",
        data["index"].ntotal,
        "chunks"
    )


# ---------------------------------------
# RETRIEVE INFORMATION
# ---------------------------------------

def retrieve_information(
    disease,
    top_k=3
):

    disease = disease.lower().replace(" ", "_")

    if disease not in disease_indexes:

        return []


    disease_data = disease_indexes[disease]

    index = disease_data["index"]
    disease_chunks = disease_data["chunks"]


    query = (
        "Medical information about "
        + disease.replace("_", " ")
    )


    query_embedding = embedding_model.encode(
        [query],
        convert_to_numpy=True
    )


    number_to_retrieve = min(
        top_k,
        len(disease_chunks)
    )


    distances, indices = index.search(
        query_embedding.astype("float32"),
        number_to_retrieve
    )


    results = []


    for index_position in indices[0]:

        if index_position < 0:
            continue

        results.append(
            disease_chunks[index_position]["text"]
        )


    return results


# ---------------------------------------
# TEST
# ---------------------------------------

if __name__ == "__main__":

    disease = "alopecia_areata"

    results = retrieve_information(
        disease,
        top_k=3
    )


    print("\n==============================")
    print("RAG RETRIEVAL TEST")
    print("==============================")

    print("Disease:", disease)

    print(
        "Retrieved chunks:",
        len(results)
    )


    for i, result in enumerate(
        results,
        1
    ):

        print(
            f"\nResult {i}"
        )

        print(result)