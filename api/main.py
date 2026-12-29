import logging
import re
import uuid

from pathlib import Path

from dotenv import load_dotenv

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types


# =====================================================
# STEP 1: LOAD ENVIRONMENT VARIABLES
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

ENV_PATH = BASE_DIR / "scripts" / ".env"

load_dotenv(dotenv_path=ENV_PATH)


# =====================================================
# STEP 2: IMPORT EXISTING GOOGLE ADK WORKFLOW
# =====================================================

from claims_agent.agent import root_agent


# =====================================================
# STEP 3: FASTAPI CONFIGURATION
# =====================================================

app = FastAPI(
    title="Intelligent Claims Processing API",
    description=(
        "REST API exposing the existing Google ADK "
        "multi-agent claims recommendation workflow."
    ),
    version="1.0.0"
)

logger = logging.getLogger(__name__)

APP_NAME = "intelligent_claims_processing"


# =====================================================
# STEP 4: INITIALIZE ADK RUNNER
# =====================================================

session_service = InMemorySessionService()

runner = Runner(
    agent=root_agent,
    app_name=APP_NAME,
    session_service=session_service
)


# =====================================================
# STEP 5: REQUEST SCHEMA
# =====================================================

class ClaimRequest(BaseModel):

    message: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Natural-language request from the user"
    )


# =====================================================
# STEP 6: HEALTH CHECK
# =====================================================

@app.get("/health")
async def health_check():

    return {
        "status": "healthy",
        "service": "Intelligent Claims Processing"
    }


# =====================================================
# STEP 7: EXPOSE AGENT WORKFLOW
# =====================================================

@app.post("/api/v1/claims/claim_recommendation")
async def generate_claim_recommendation(request: ClaimRequest):

    user_query = request.message.strip()

    if not user_query:
        raise HTTPException(
            status_code=422,
            detail="User message cannot be empty"
            )


    # Create a unique session for this request.
    user_id = "api_user"

    session_id = str(uuid.uuid4())

    try:

        session = await session_service.create_session(
            app_name=APP_NAME,
            user_id=user_id,
            session_id=session_id
        )

        # Send only the claim ID to the agent.
        user_message = types.Content(
                                    role="user",
                                    parts=[
                                            types.Part.from_text(
                                            text=user_query
                                                    )
                                        ]
                                    )

        final_response = None
        workflow_error = None

        # Execute existing two-agent workflow.
        async for event in runner.run_async(
            user_id=user_id,
            session_id=session.id,
            new_message=user_message
        ):

            if getattr(event, "error_code", None):
                workflow_error = event.error_code

            if event.is_final_response():

                if event.content and event.content.parts:

                    text_parts = [
                        part.text
                        for part in event.content.parts
                        if getattr(part, "text", None)
                    ]

                    if text_parts:
                        final_response = "\n".join(text_parts)

        if workflow_error:
            logger.error(
                "ADK workflow returned an error"
            )

            raise HTTPException(
                status_code=503,
                detail="Agent workflow failed"
            )

        if not final_response:

            raise HTTPException(
                status_code=503,
                detail="Agent returned no recommendation"
            )

        return {
            "status": "success",
            "user_query": user_query,
            "response": final_response
        }

    except HTTPException:
        raise

    except Exception:

        logger.exception(
            "Unexpected ADK workflow failure"
        )

        raise HTTPException(
            status_code=503,
            detail="Claim evaluation service unavailable"
        )

    finally:
        # Remove the request-specific session.
        try:
            await session_service.delete_session(
                app_name=APP_NAME,
                user_id=user_id,
                session_id=session_id
            )
        except Exception:
            logger.warning(
                "Could not delete evaluation session"
            )
