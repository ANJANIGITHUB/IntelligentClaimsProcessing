from functools import lru_cache

from scripts.retrieval_generation import (
    initialize_components,
    retrieve_documents,
    generate_response,
    generate_recommendation_message
)


@lru_cache(maxsize=1)
def get_components():
    """
    Initialize Pinecone, reranker, and OpenAI once.
    Reuse them across tool calls.
    """
    return initialize_components()


def describe_clinical_note_status(status: str) -> str:

    status_mapping = {
        "available_readable_matching":
            "The clinical note is available, readable, "
            "and matches the billed service and encounter date.",

        "missing_initially":
            "The clinical note is missing from the initial "
            "attachment inventory.",

        "unreadable":
            "The clinical note is present but unreadable.",

        "conflicting":
            "The clinical note conflicts with the billed claim.",

        "available":
            "The clinical note is available, but its "
            "contents have not been verified."
    }

    return status_mapping.get(
        status,
        "Clinical documentation status is unknown."
    )


def recommend_claim(
    claim_data: dict,
    sop_version: str
) -> dict:
    """
    Generate an SOP-based candidate recommendation.

    Args:
        claim_data: Claim details and verified evidence
            supplied by the calling application.
        sop_version: Applicable SOP version.

    Returns:
        Structured recommendation and readable message.
    """

    claim_id = str(claim_data.get("claim_id", ""))
    edit_code = str(claim_data.get("edit_code", ""))

    if not claim_id or not edit_code or not sop_version:
        return {
            "status": "error",
            "candidate_disposition": "MANUAL_REVIEW",
            "error": "Missing claim ID, edit code, or SOP version.",
            "human_review_required": True
        }

    try:
        vector_store, reranker, llm = get_components()

        clinical_note_description = describe_clinical_note_status(
                    claim_data.get("clinical_note_status", "unknown")
                    )

        # Build query dynamically
        query = (
        f"Evaluate claim {claim_id} with edit code {edit_code}. "
        f"{clinical_note_description} "
        "Retrieve applicable SOP approval criteria, "
        "denial criteria, required evidence, "
        "manual review conditions, and exceptions."
        )


        # Build query dynamically
        # query = (
        #     f"Evaluate claim {claim_id} with edit code "
        #     f"{edit_code}. Clinical note status: "
        #     f"{claim_data.get('clinical_note_status', 'unknown')}. "
        #     "Find applicable SOP criteria, required evidence, "
        #     "manual review conditions, and exceptions."
        # )

        # STEP 1: RETRIEVAL
        retrieved_documents = retrieve_documents(
            query=query,
            edit_code=edit_code,
            sop_version=sop_version,
            vector_store=vector_store,
            reranker=reranker
        )

        # STEP 2: GENERATION
        response = generate_response(
            claim_data=claim_data,
            retrieved_documents=retrieved_documents,
            llm=llm
        )

        # STEP 3: READABLE RECOMMENDATION
        message = generate_recommendation_message(
            response
        )

        return {
            "status": "success",
            "claim_id": claim_id,
            "recommendation": response,
            "recommendation_message": message
        }

    except Exception:
        return {
            "status": "error",
            "claim_id": claim_id,
            "candidate_disposition": "MANUAL_REVIEW",
            "error": "Recommendation processing failed.",
            "human_review_required": True
        }