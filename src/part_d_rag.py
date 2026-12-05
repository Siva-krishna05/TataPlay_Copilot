
"""Policy document retrieval and grounded question answering."""

import os
import re
import sys

import pandas as pd
import chromadb
from chromadb.utils import embedding_functions

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from llm_client import call_llm, reset_recovered_rate_limits
import mock_llm


# --------------------------------------------------
# 1. PROJECT PATHS AND CONSTANTS
# --------------------------------------------------

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

POLICY_DIR = os.path.join(ROOT, "data", "policies")
RAW_DIR = os.path.join(ROOT, "data", "raw")
OUTPUT_DIR = os.path.join(ROOT, "outputs")

FALLBACK = "I don't have enough information to answer that."

POLICY_FILES = [
    "cancellation_policy.txt",
    "plan_change_policy.txt",
    "recharge_and_refund_policy.txt",
    "retention_offers_policy.txt",
    "technical_support_policy.txt",
]


# --------------------------------------------------
# 2. TEXT CHUNKING
# --------------------------------------------------

def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping character chunks."""

    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Size must be positive and greater than overlap.")

    chunks = []
    start = 0

    while start < len(text) and (
        start + overlap < len(text) or not chunks
    ):
        chunk = text[start:start + size]

        if chunk.strip():
            chunks.append(chunk)

        if start + size >= len(text):
            break

        start += size - overlap

    return chunks


# --------------------------------------------------
# 3. LOAD POLICY DOCUMENTS
# --------------------------------------------------

def load_policy_documents():
    """Load all five policy documents and return their text."""

    documents = {}

    for filename in POLICY_FILES:
        path = os.path.join(POLICY_DIR, filename)

        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Policy file not found: {path}"
            )

        with open(path, "r", encoding="utf-8") as file:
            documents[filename] = file.read()

    return documents


# --------------------------------------------------
# 4. CREATE EMBEDDING FUNCTION
# --------------------------------------------------

def create_embedding_function():
    """Create SentenceTransformer embeddings with an ONNX fallback."""

    try:
        embedding_function = (
            embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name="all-MiniLM-L6-v2"
            )
        )

        print("Using SentenceTransformer embeddings.")

        return embedding_function

    except Exception as error:
        print(
            "SentenceTransformer could not be initialized."
        )
        print("Reason:", error)
        print("Trying ONNX MiniLM embeddings...")

        embedding_function = (
            embedding_functions.ONNXMiniLM_L6_V2()
        )

        print("Using ONNX MiniLM embeddings.")

        return embedding_function


# --------------------------------------------------
# 5. BUILD CHROMA VECTOR STORE
# --------------------------------------------------

def build_vector_store(size=400, overlap=60):
    """Create an in-memory Chroma collection using cosine distance."""

    documents = load_policy_documents()

    client = chromadb.Client()

    collection_name = (
        f"tataplay_policy_{size}_{overlap}"
    )

    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    embedding_function = create_embedding_function()

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=embedding_function,
    )

    ids = []
    texts = []
    metadatas = []

    for filename, text in documents.items():

        chunks = chunk_text(
            text,
            size=size,
            overlap=overlap,
        )

        print(f"{filename}: {len(chunks)} chunks")

        for index, chunk in enumerate(chunks):

            ids.append(f"{filename}_{index}")
            texts.append(chunk)

            metadatas.append({
                "source": filename,
                "chunk": index,
            })

    if not texts:
        raise ValueError("No policy chunks were created.")

    collection.add(
        ids=ids,
        documents=texts,
        metadatas=metadatas,
    )

    print("\nVector store created successfully.")
    print("Total chunks:", len(ids))
    print("Chunk size:", size)
    print("Overlap:", overlap)

    return collection


# --------------------------------------------------
# 6. RETRIEVE TOP-K POLICY CHUNKS
# --------------------------------------------------

def retrieve(collection, query, k=3):
    """Retrieve the most similar policy chunks for a query."""

    total_chunks = collection.count()

    if total_chunks == 0:
        return []

    k = min(k, total_chunks)

    result = collection.query(
        query_texts=[query],
        n_results=k,
        include=[
            "documents",
            "metadatas",
            "distances",
        ],
    )

    retrieved = []

    for document, metadata, distance in zip(
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    ):

        retrieved.append({
            "source": metadata["source"],
            "chunk": metadata["chunk"],
            "similarity": 1 - float(distance),
            "text": document,
        })

    return retrieved


# --------------------------------------------------
# 7. CONVERT LANGCHAIN MESSAGES TO LLM MESSAGES
# --------------------------------------------------

def langchain_llm(prompt_value):
    """Convert LangChain messages and send them to the LLM client."""

    messages = []

    for message in prompt_value.to_messages():

        role = {
            "system": "system",
            "human": "user",
            "ai": "assistant",
        }.get(message.type, "user")

        messages.append({
            "role": role,
            "content": str(message.content),
        })

    return call_llm(messages)


# --------------------------------------------------
# 8. FORMAT RETRIEVED POLICY CONTEXT
# --------------------------------------------------

def make_context(retrieved):
    """Format retrieved policy chunks with their source filenames."""

    parts = []

    for item in retrieved:

        parts.append(
            f"[{item['source']}]\n{item['text']}"
        )

    return "\n\n".join(parts)


# --------------------------------------------------
# 9. GROUNDED POLICY QUESTION ANSWERING
# --------------------------------------------------

def answer_question(collection, question, threshold=0.32):
    """Answer policy questions only when retrieval passes the threshold."""

    retrieved = retrieve(
        collection,
        question,
        k=3,
    )

    if not retrieved:
        return FALLBACK, retrieved

    best_similarity = retrieved[0]["similarity"]

    if best_similarity < threshold:
        return FALLBACK, retrieved

    context = make_context(retrieved)

    system_prompt = """
POLICY ASSISTANT

You are a customer-support policy assistant.

Answer the customer's question using only the supplied policy context.

Rules:
- Do not invent policy rules.
- Do not invent prices, timelines or exceptions.
- Do not use outside knowledge.
- If the supplied context does not contain the answer,
  respond exactly:
  I don't have enough information to answer that.
""".strip()

    user_prompt = (
        "POLICY CONTEXT:\n"
        + context
        + "\n\nQUESTION:\n"
        + question
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{user_prompt}"),
    ])

    chain = prompt | langchain_llm | StrOutputParser()

    answer = chain.invoke({
        "user_prompt": user_prompt
    })

    return answer.strip(), retrieved


# --------------------------------------------------
# 10. KEYWORD BASELINE
# --------------------------------------------------

def keyword_baseline(question, documents):
    """Rank policy documents by shared non-stopword keywords."""

    words = set(
        re.findall(r"[a-z]+", question.lower())
    )

    words -= set(mock_llm.STOP)

    scores = []

    for filename, text in documents.items():

        policy_words = set(
            re.findall(r"[a-z]+", text.lower())
        )

        policy_words -= set(mock_llm.STOP)

        score = len(words & policy_words)

        scores.append((filename, score))

    scores.sort(
        key=lambda item: (-item[1], item[0])
    )

    return scores


# --------------------------------------------------
# 11. NORMALIZE EXPECTED POLICY FILE
# --------------------------------------------------

def normalize_expected_file(value):
    """Normalize missing and unanswerable expected-file values."""

    if pd.isna(value):
        return "none"

    value = str(value).strip()

    if value.lower() in {
        "",
        "none",
        "nan",
        "null",
    }:
        return "none"

    return os.path.basename(value)


# --------------------------------------------------
# 12. EVALUATE RAG
# --------------------------------------------------

def evaluate_rag(collection):
    """Evaluate retrieval, keyword baseline and grounded answers."""

    eval_path = os.path.join(
        RAW_DIR,
        "policy_eval.csv",
    )

    evaluation = pd.read_csv(eval_path)

    documents = load_policy_documents()

    # Reset mock LLM state and recovered rate-limit counter.
    mock_llm.reset()
    reset_recovered_rate_limits()

    rows = []

    # Create the ungrounded chain once.
    ungrounded_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "POLICY ASSISTANT. Answer the question."
        ),
        ("human", "{question}"),
    ])

    ungrounded_chain = (
        ungrounded_prompt
        | langchain_llm
        | StrOutputParser()
    )

    for _, row in evaluation.iterrows():

        question = str(row["question"])

        expected_file = normalize_expected_file(
            row["expected_file"]
        )

        # Retrieve top 3 policy chunks.
        retrieved = retrieve(
            collection,
            question,
            k=3,
        )

        if retrieved:

            top1 = retrieved[0]

            top1_source = top1["source"]
            top1_similarity = top1["similarity"]

        else:

            top1_source = ""
            top1_similarity = 0.0

        # Check whether expected policy file exists in top 3.
        hit_at_3 = any(
            item["source"] == expected_file
            for item in retrieved
        )

        # Grounded answer.
        grounded_answer, _ = answer_question(
            collection,
            question,
            threshold=0.32,
        )

        # Ungrounded answer without retrieved policy context.
        ungrounded_answer = ungrounded_chain.invoke({
            "question": question
        })

        # Keyword baseline.
        keyword_scores = keyword_baseline(
            question,
            documents,
        )

        keyword_top1_source = (
            keyword_scores[0][0]
            if keyword_scores
            else ""
        )

        keyword_hit_at_1 = (
            expected_file != "none"
            and keyword_top1_source == expected_file
        )

        rows.append({

            "question": question,

            "expected_file": expected_file,

            "top1_source": top1_source,

            "top1_similarity": round(
                top1_similarity,
                4,
            ),

            "top3_sources": " | ".join(
                item["source"]
                for item in retrieved
            ),

            "hit_at_3": hit_at_3,

            "keyword_top1_source": keyword_top1_source,

            "keyword_hit_at_1": keyword_hit_at_1,

            "grounded_answer": grounded_answer,

            "ungrounded_answer": ungrounded_answer,

        })

    result_df = pd.DataFrame(rows)

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True,
    )

    output_path = os.path.join(
        OUTPUT_DIR,
        "rag_eval.csv",
    )

    result_df.to_csv(
        output_path,
        index=False,
    )

    # --------------------------------------------------
    # EVALUATION METRICS
    # --------------------------------------------------

    answerable = result_df[
        result_df["expected_file"] != "none"
    ]

    unanswerable = result_df[
        result_df["expected_file"] == "none"
    ]

    hit_count = int(
        answerable["hit_at_3"].sum()
    )

    keyword_count = int(
        answerable["keyword_hit_at_1"].sum()
    )

    print("\n" + "=" * 55)
    print("PART D - POLICY RAG EVALUATION")
    print("=" * 55)

    print("\n1. DATASET")
    print("Total questions:", len(result_df))
    print("Answerable questions:", len(answerable))
    print("Unanswerable questions:", len(unanswerable))

    print("\n2. VECTOR RETRIEVAL")
    print(
        "Correct expected policy in top 3:",
        f"{hit_count}/{len(answerable)}",
    )

    print("\n3. KEYWORD BASELINE")
    print(
        "Correct expected policy at top 1:",
        f"{keyword_count}/{len(answerable)}",
    )

    print("\n4. ANSWERABLE SIMILARITY RANGE")

    if not answerable.empty:

        print(
            "Minimum:",
            round(
                answerable["top1_similarity"].min(),
                4,
            ),
        )

        print(
            "Maximum:",
            round(
                answerable["top1_similarity"].max(),
                4,
            ),
        )

    print("\n5. UNANSWERABLE SIMILARITIES")

    if not unanswerable.empty:

        print(
            unanswerable[
                ["question", "top1_similarity"]
            ].to_string(index=False)
        )

    print("\n6. SELECTED THRESHOLD")
    print("Threshold:", 0.32)

    print("\n7. GROUNDED FALLBACK COUNT")

    fallback_count = (
        result_df["grounded_answer"] == FALLBACK
    ).sum()

    print("Fallback answers:", int(fallback_count))

    print("\n8. OUTPUT")
    print("Saved:", output_path)

    print("=" * 55)

    return result_df


# --------------------------------------------------
# 13. COMPARE CHUNK SIZES
# --------------------------------------------------

def compare_chunk_sizes():
    """Compare retrieval performance for 400/60 and 200/30 chunks."""

    print("\n" + "=" * 55)
    print("CHUNK SIZE COMPARISON")
    print("=" * 55)

    evaluation = pd.read_csv(
        os.path.join(
            RAW_DIR,
            "policy_eval.csv",
        )
    )

    configurations = [
        (400, 60),
        (200, 30),
    ]

    for size, overlap in configurations:

        collection = build_vector_store(
            size=size,
            overlap=overlap,
        )

        correct = 0
        total_answerable = 0

        for _, row in evaluation.iterrows():

            expected = normalize_expected_file(
                row["expected_file"]
            )

            if expected == "none":
                continue

            total_answerable += 1

            retrieved = retrieve(
                collection,
                str(row["question"]),
                k=3,
            )

            if any(
                item["source"] == expected
                for item in retrieved
            ):
                correct += 1

        print(
            f"\nChunk size {size}/{overlap}: "
            f"{correct}/{total_answerable} correct in top 3"
        )

    print("=" * 55)


# --------------------------------------------------
# 14. MAIN FUNCTION
# --------------------------------------------------

def run_rag():
    """Build the policy vector store and run all RAG evaluations."""

    print("\nStarting Part D - Policy RAG...")

    collection = build_vector_store(
        size=400,
        overlap=60,
    )

    results = evaluate_rag(collection)

    compare_chunk_sizes()

    print("\nPart D RAG execution completed.")

    return results


# --------------------------------------------------
# 15. SCRIPT ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    run_rag()
