from pathlib import Path

from dotenv import load_dotenv

from google.adk.agents import Agent
from google.adk.workflow import Workflow

from google.adk.integrations.openai import OpenAILlm
from google.adk.tools import ToolContext
import re


# =====================================================
# STEP 1: LOAD ENVIRONMENT VARIABLES
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

ENV_PATH = BASE_DIR / "scripts" / ".env"

load_dotenv(dotenv_path=ENV_PATH)


# =====================================================
# STEP 2: IMPORT EXISTING TOOLS
# =====================================================

from scripts.claims_database_tool import get_claim_details

from scripts.claims_recomendation_tool import recommend_claim


# =====================================================
# STEP 3: AGENT 1 TOOL
# RETRIEVE CLAIM AND SAVE IN SESSION STATE
# =====================================================

def fetch_claim(
    claim_id: str,
    tool_context: ToolContext
) -> dict:
    """
    Retrieve claim details from PostgreSQL.

    Args:
        claim_id: Unique claim identifier, e.g. CLM1004.

    Returns:
        Claim retrieval status and identifiers.
    """

    if not re.fullmatch(
        r"[A-Za-z0-9_-]{1,50}",
        claim_id
    ):
        return {
            "status": "error",
            "message": "Invalid claim ID format"
        }

    # Clear previous claim data
    tool_context.state["claim_data"] = None
    tool_context.state["claim_loaded"] = False

    # Call existing PostgreSQL function
    result = get_claim_details(claim_id)

    if result.get("status") != "success":

        return {
            "status": result.get("status", "error"),
            "claim_id": claim_id,
            "message": result.get(
                "message",
                "Claim retrieval failed"
            )
        }

    claim_data = result.get("claim_data", {})

    # Validate mandatory fields
    required_fields = [
        "claim_id",
        "edit_code",
        "sop_version"
    ]

    missing_fields = [
        field
        for field in required_fields
        if not claim_data.get(field)
    ]

    if missing_fields:

        return {
            "status": "error",
            "claim_id": claim_id,
            "message": "Missing mandatory claim fields",
            "missing_fields": missing_fields
        }

    if str(claim_data["claim_id"]) != claim_id:

        return {
            "status": "error",
            "claim_id": claim_id,
            "message": "Claim ID mismatch"
        }

    # Store claim data for Agent 2
    tool_context.state["claim_data"] = claim_data
    tool_context.state["claim_loaded"] = True

    return {
        "status": "success",
        "claim_id": claim_id,
        "edit_code": claim_data["edit_code"],
        "sop_version": claim_data["sop_version"],
        "message": "Claim retrieved successfully"
    }


# =====================================================
# STEP 4: AGENT 2 TOOL
# READ CLAIM FROM SESSION AND GENERATE RECOMMENDATION
# =====================================================

def evaluate_claim(
    tool_context: ToolContext
) -> dict:
    """
    Evaluate the claim retrieved by Agent 1.

    Uses claim details stored in ADK session state.

    Returns:
        SOP-based candidate recommendation.
    """

    # Check whether Agent 1 loaded the claim
    if not tool_context.state.get("claim_loaded"):

        return {
            "status": "error",
            "candidate_disposition": "MANUAL_REVIEW",
            "message": "No valid claim data available",
            "human_review_required": True
        }

    # Retrieve claim data from session
    claim_data = tool_context.state.get("claim_data")

    if not isinstance(claim_data, dict):

        return {
            "status": "error",
            "candidate_disposition": "MANUAL_REVIEW",
            "message": "Claim data is invalid",
            "human_review_required": True
        }

    sop_version = claim_data.get("sop_version")

    if not sop_version:

        return {
            "status": "error",
            "candidate_disposition": "MANUAL_REVIEW",
            "message": "SOP version missing",
            "human_review_required": True
        }

    # Call existing RAG recommendation function
    result = recommend_claim(
        claim_data=claim_data,
        sop_version=str(sop_version)
    )

    return result


# =====================================================
# STEP 5: CREATE AGENT 1
# CLAIM DATA RETRIEVAL AGENT
# =====================================================

claim_data_agent = Agent(

    name="claim_data_agent",

    model=OpenAILlm(
        model="gpt-4o"
    ),

    description=(
        "Retrieves healthcare claim details "
        "from PostgreSQL."
    ),

    instruction="""
    You are a Claim Data Retrieval Agent.

    Your responsibility is to retrieve claim details
    from PostgreSQL.

    Follow these instructions:

    1. Identify the claim ID provided by the user.

    2. If no claim ID is provided, ask the user
       to provide one.

    3. Call fetch_claim using the claim ID.

    4. Check whether claim retrieval succeeded.

    5. If successful, confirm the claim was loaded.

    6. If unsuccessful, report the retrieval failure.

    7. Do not invent or modify claim details.

    8. Do not generate claim recommendations.

    Your responsibility ends after claim retrieval.
    """,

    tools=[
        fetch_claim
    ]
)


# =====================================================
# STEP 6: CREATE AGENT 2
# CLAIMS RECOMMENDATION AGENT
# =====================================================

recommendation_agent = Agent(

    name="recommendation_agent",

    model=OpenAILlm(
        model="gpt-4o"
    ),

    description=(
        "Evaluates claims using applicable SOP rules "
        "through the RAG recommendation tool."
    ),

    instruction="""
    You are a Healthcare Claims Recommendation Agent.

    Your responsibility is to evaluate the claim
    retrieved by the Claim Data Agent.

    Follow these instructions:

    1. Call evaluate_claim.

    2. The tool retrieves claim details from
       ADK session state.

    3. The tool identifies the applicable SOP
       using the claim's edit code and version.

    4. The tool performs:
       - Metadata filtering
       - Semantic search
       - BM25 keyword search
       - Hybrid retrieval
       - Cross-encoder reranking
       - Parent-context retrieval
       - SOP-based recommendation generation

    5. Read the recommendation returned by the tool.

    6. Present:
       - Claim ID
       - Edit code
       - SOP ID and version
       - Candidate disposition
       - Supporting rationale
       - SOP citations
       - Human-review requirements

    7. Never issue a final claim approval or denial.

    8. If evaluation fails, require manual review.

    9. Never invent claim evidence or SOP rules.

    10. Do not change the recommendation returned
        by the tool.
    """,

    tools=[
        evaluate_claim
    ]
)


# =====================================================
# STEP 7: MULTI-AGENT ORCHESTRATION
# =====================================================

root_agent = Workflow(
    name="intelligent_claims_processing",

    description=(
        "Multi-agent healthcare claims processing "
        "using PostgreSQL and SOP-based RAG."
    ),

    edges=[
        (
            "START",
            claim_data_agent,
            recommendation_agent
        )
    ]
)