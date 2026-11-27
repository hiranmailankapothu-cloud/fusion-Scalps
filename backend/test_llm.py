from rag.rag_engine import retrieve_information
from rag.llm_engine import generate_explanation


# ---------------------------------------------------------
# Test data
# ---------------------------------------------------------

disease = "alopecia_areata"
confidence = 99.53


# ---------------------------------------------------------
# Step 1: Retrieve information using RAG
# ---------------------------------------------------------

print("\n========================================")
print("STEP 1: RAG RETRIEVAL")
print("========================================")

print("\nDisease:", disease)

retrieved_information = retrieve_information(
    disease,
    top_k=3
)

print("\nRetrieved chunks:", len(retrieved_information))

for i, item in enumerate(retrieved_information, 1):

    print(f"\n---------- Result {i} ----------")
    print(item)


# ---------------------------------------------------------
# Step 2: Generate LLM explanation
# ---------------------------------------------------------

print("\n========================================")
print("STEP 2: LLM GENERATION")
print("========================================")

print("\nSending retrieved information to OpenRouter...")

explanation = generate_explanation(
    disease,
    confidence,
    retrieved_information
)


# ---------------------------------------------------------
# Step 3: Display final explanation
# ---------------------------------------------------------

print("\n========================================")
print("RAG + LLM FINAL RESULT")
print("========================================")

print("\nPredicted disease:", disease)
print("Model confidence:", confidence, "%")

print("\nAI-ASSISTED EXPLANATION:")
print("----------------------------------------")
print(explanation)

print("\n========================================")
print("TEST COMPLETED")
print("========================================")