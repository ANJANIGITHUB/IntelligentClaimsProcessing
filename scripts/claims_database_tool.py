import os
import json
from pathlib import Path

import psycopg2
from psycopg2.extras import RealDictCursor
from dotenv import load_dotenv


ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=ENV_PATH)


def get_claim_details(claim_id: str) -> dict:
    """
    Retrieve claim details from PostgreSQL.

    Args:
        claim_id: Unique claim identifier, e.g. CLM2001.

    Returns:
        Claim details including edit code, SOP version,
        procedure code, and evidence identifiers.
    """

    query = """
        SELECT
            claim_id,
            edit_code,
            sop_version,
            procedure_code,
            clinical_note_status,
            evidence_record_ids,
            document_request_completed,
            human_verification_completed
        FROM claims
        WHERE claim_id = %s
    """

    try:
        with psycopg2.connect(
            host=os.environ["POSTGRES_HOST"],
            port=os.getenv("POSTGRES_PORT", "5433"),
            dbname=os.environ["POSTGRES_DB"],
            user=os.environ["POSTGRES_USER"],
            password=os.environ["POSTGRES_PASSWORD"],
            connect_timeout=10
        ) as conn:

            with conn.cursor(
                cursor_factory=RealDictCursor
            ) as cursor:

                cursor.execute(query, (claim_id,))

                record = cursor.fetchone()

        if not record:
            return {
                "status": "not_found",
                "claim_id": claim_id,
                "message": "Claim not found"
            }

        claim_data = dict(record)

        evidence_ids = claim_data.get(
            "evidence_record_ids"
        )

        if isinstance(evidence_ids, str):
            evidence_ids = json.loads(evidence_ids)

        claim_data["evidence_record_ids"] = (
            evidence_ids if isinstance(evidence_ids, list) else []
        )

        return {
            "status": "success",
            "claim_data": claim_data
        }

    except Exception:
        return {
            "status": "error",
            "claim_id": claim_id,
            "message": "Unable to retrieve claim details"
        }

