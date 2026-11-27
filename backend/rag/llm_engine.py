import os
from openai import OpenAI


# ---------------------------------------------------------
# OpenRouter API configuration
# ---------------------------------------------------------

api_key = os.getenv("OPENROUTER_API_KEY")

if not api_key:
    raise RuntimeError(
        "OPENROUTER_API_KEY environment variable is not set."
    )


client = OpenAI(
    api_key=api_key,
    base_url="https://openrouter.ai/api/v1"
)


# Free model router
MODEL_NAME = "openrouter/free"


# ---------------------------------------------------------
# Generate explanation using RAG context
# ---------------------------------------------------------

def generate_explanation(
    disease,
    confidence,
    retrieved_information
):

    if confidence is not None and confidence <= 1.0:
        confidence = confidence * 100.0

    # Combine retrieved RAG chunks
    medical_context = "\n\n".join(
        retrieved_information
    )

    prompt = f"""
You are a medical information assistant for an
AI-based scalp disease research application.

The image classification model produced:

Predicted condition: {disease}
Model confidence: {confidence:.2f}%

The following information was retrieved from the
application's curated medical knowledge base.

---------------- MEDICAL KNOWLEDGE ----------------

{medical_context}

-------------- END MEDICAL KNOWLEDGE ----------------


Based ONLY on the supplied medical knowledge, provide
a short, easy-to-understand explanation.

Include:

1. What the predicted condition is.
2. Common features associated with the condition.
3. General diagnosis or management information only if
   it is supported by the retrieved information.
4. A clear statement that the AI prediction is NOT a
   confirmed medical diagnosis.


IMPORTANT RULES:

- Use only the supplied medical knowledge.
- Do not invent medical facts.
- Do not diagnose the person.
- Do not interpret the confidence percentage as medical certainty.
- Do not recommend a specific treatment for this individual.
- Do not claim that the image model clinically confirmed the condition.
- Do not replace medical terms with informal alternatives.
- Use "dermatologist" rather than "skin doctor".
- Preserve important medical terminology from the knowledge base.
- Keep the explanation concise and patient-friendly.
- Clearly state that professional medical evaluation is required
  for diagnosis.
"""


    # -----------------------------------------------------
    # Send request to OpenRouter
    # -----------------------------------------------------

    try:

        response = client.chat.completions.create(
            model=MODEL_NAME,

            messages=[
                {
                    "role": "system",
                    "content": (
                        "You provide grounded medical information "
                        "using only the supplied knowledge. "
                        "Preserve the medical terminology used "
                        "in the supplied knowledge."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],

            temperature=0.2,
            max_tokens=500
        )

        explanation = response.choices[0].message.content

        return explanation


    except Exception as e:

        print("LLM ERROR:", str(e))

        raise RuntimeError(
            f"OpenRouter LLM request failed: {str(e)}"
        )


# ---------------------------------------------------------
# Simple standalone test
# ---------------------------------------------------------

if __name__ == "__main__":

    print(
        "OpenRouter LLM engine loaded successfully."
    )

    print(
        "Model:",
        MODEL_NAME
    )