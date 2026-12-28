"""
Project : Intelligent Claims Processing
Version : 1.0
Author  : Anjani Kumar
Date    : 24 Dec 2026
Objective: To develop an AI-powered healthcare claims processing solution leveraging Generative AI, Agentic AI, 
           and Retrieval-Augmented Generation (RAG) to automate claim evaluation and provide accurate, explainable, 
           and SOP-compliant adjudication recommendations.
"""

#Import Required Libraries

import os
import re
import html
import time
import hashlib
import sqlite3
import unicodedata
from pathlib import Path
from datetime import datetime, timezone
import tiktoken
from dotenv import load_dotenv
from langchain_core.documents import Document

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader
)

from langchain_experimental.text_splitter import SemanticChunker
from langchain_text_splitters import TokenTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec


# ============================================================
# 1. CONFIGURATION
# ============================================================

load_dotenv()

DOCUMENT_FOLDER = Path("SOPs")
SQLITE_DB = "parent_sections.db"

INDEX_NAME = os.getenv(
    "PINECONE_INDEX_NAME",
    "claims-sop-index"
)

NAMESPACE = os.getenv(
    "PINECONE_NAMESPACE",
    "claims-training"
)

EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSION = 1536

MAX_CHUNK_TOKENS = 400
CHUNK_OVERLAP = 50
SEMANTIC_THRESHOLD = 85

# Semantic chunking is applied only when a
# subsection exceeds this token count.
SEMANTIC_TRIGGER_TOKENS = 400


# ============================================================
# 2. INITIALIZE OPENAI EMBEDDINGS
# ============================================================

embedding_model = OpenAIEmbeddings(
    model=EMBEDDING_MODEL
)

tokenizer = tiktoken.get_encoding("o200k_base")


def count_tokens(text: str) -> int:
    return len(tokenizer.encode(text))


# ============================================================
# 3. INITIALIZE PINECONE VECTOR DATABASE
# ============================================================

def initialize_pinecone():

    pc = Pinecone(
        api_key=os.environ["PINECONE_API_KEY"]
    )

    if not pc.has_index(INDEX_NAME):

        print("Creating Pinecone index...")

        pc.create_index(
            name=INDEX_NAME,
            dimension=EMBEDDING_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )

    for _ in range(90):

        description = pc.describe_index(INDEX_NAME)

        if description.status["ready"]:
            break

        time.sleep(2)

    else:
        raise TimeoutError("Pinecone index not ready")

    description = pc.describe_index(INDEX_NAME)

    if description.dimension != EMBEDDING_DIMENSION:
        raise ValueError(
            "Pinecone index dimension mismatch"
        )

    return PineconeVectorStore(
        index=pc.Index(INDEX_NAME),
        embedding=embedding_model,
        namespace=NAMESPACE
    )


# ============================================================
# 4. INITIALIZE SQLITE
# ============================================================

def initialize_database():

    with sqlite3.connect(SQLITE_DB) as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                document_key TEXT PRIMARY KEY,
                document_id TEXT,
                version TEXT,
                edit_code TEXT,
                effective_date TEXT,
                title TEXT,
                file_path TEXT,
                file_hash TEXT,
                indexed_at TEXT
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS parent_sections (
                parent_id TEXT PRIMARY KEY,
                document_key TEXT,
                section_id TEXT,
                section_title TEXT,
                content TEXT,
                page_start INTEGER,
                page_end INTEGER
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS subsections (
                subsection_id TEXT PRIMARY KEY,
                parent_id TEXT,
                document_key TEXT,
                subsection_title TEXT,
                content TEXT,
                page_start INTEGER,
                page_end INTEGER
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                document_key TEXT,
                parent_id TEXT,
                subsection_id TEXT,
                chunk_index INTEGER,
                token_count INTEGER
            )
        """)


# ============================================================
# 5. LOAD PDF AND WORD DOCUMENTS
# ============================================================

def load_document(file_path):

    file_path = Path(file_path)

    if file_path.suffix.lower() == ".pdf":

        loader = PyPDFLoader(
            str(file_path),
            mode="page"
        )

    elif file_path.suffix.lower() == ".docx":

        loader = Docx2txtLoader(str(file_path))

    else:
        raise ValueError("Unsupported document format")

    return loader.load()


# ============================================================
# 6. TEXT CLEANSING
# ============================================================

def clean_text(text):

    # Decode HTML entities such as &#160;
    text = html.unescape(text)

    # Normalize Unicode
    text = unicodedata.normalize("NFKC", text)

    # Normalize line endings
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Remove zero-width characters
    text = re.sub(
        r"[\u200B-\u200D\uFEFF]",
        "",
        text
    )

    # Remove unwanted control characters
    text = "".join(
        char for char in text
        if char in "\n\t"
        or unicodedata.category(char) != "Cc"
    )

    # Normalize horizontal whitespace
    text = re.sub(r"[ \t]+", " ", text)

    # Remove excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ============================================================
# 7. FILE HASH
# ============================================================

def calculate_file_hash(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            sha256.update(block)

    return sha256.hexdigest()


# ============================================================
# 8. EXTRACT SOP METADATA
# ============================================================

def extract_metadata(text, file_path):

    patterns = {
        "document_id": r"Document ID:\s*(SOP-\d+)",
        "version": r"Version:\s*([\d.]+)",
        "effective_date": r"Effective:\s*(\d{4}-\d{2}-\d{2})",
        "edit_code": r"Edit code:\s*([A-Z0-9]+)"
    }

    metadata = {}

    for key, pattern in patterns.items():

        match = re.search(
            pattern,
            text,
            re.IGNORECASE
        )

        metadata[key] = (
            match.group(1) if match else ""
        )

    title_match = re.search(
        r"(?m)^(SOP-\d+)\s*\|\s*(.+)$",
        text
    )

    metadata["title"] = (
        title_match.group(2).strip()
        if title_match
        else Path(file_path).stem
    )

    metadata["file_name"] = Path(file_path).name
    metadata["file_path"] = str(Path(file_path).resolve())

    metadata["file_hash"] = calculate_file_hash(file_path)

    metadata["is_synthetic"] = (
        "SYNTHETIC TRAINING POLICY" in text.upper()
    )

    return metadata


# ============================================================
# 9. IDENTIFY HEADINGS
# ============================================================

NUMBERED_HEADING = re.compile(
    r"^(\d+(?:\.\d+)*)\.\s+(.+)$"
)

# SOP-specific unnumbered subsection headings.
# Extend this configuration for other SOP formats.
KNOWN_SUBHEADINGS = {
    "approval candidate",
    "denial candidate",
    "manual review"
}


def detect_heading(line, current_section=None):

    line = line.strip()

    match = NUMBERED_HEADING.match(line)

    if match:

        number = match.group(1)
        title = match.group(2).strip()

        # Avoid treating long procedural sentences
        # as document headings.
        if len(title) > 100 or title.endswith("."):
            return None

        # Nested numbered heading, e.g. 5.1.
        if "." in number:
            return ("subsection", number, title)

        # Top-level headings should be recognized
        # only when they advance the section sequence.
        #
        # This prevents "1. Validate..." within
        # Section 4 from becoming a new Section 1.
        expected = (
            1 if current_section is None
            else current_section + 1
        )

        if int(number) == expected:
            return ("section", number, title)

    # Unnumbered business-rule headings
    if (
        current_section is not None
        and line.lower() in KNOWN_SUBHEADINGS
    ):
        return ("subsection", None, line)

    return None


# ============================================================
# 10. BUILD DOCUMENT -> SECTION -> SUBSECTION HIERARCHY
# ============================================================

def build_hierarchy(page_documents, metadata):

    """
    Produces sections containing subsections.

    Each line retains its originating PDF page number.
    DOCX pages use 0 because Docx2txtLoader does not
    provide reliable page-level pagination.
    """

    lines = []

    for page_doc in page_documents:

        page = page_doc.metadata["page_number"]

        for line in page_doc.page_content.splitlines():
            lines.append((line, page))

    sections = []

    current_section = None
    current_subsection = None
    current_section_number = None

    def new_section(section_id, title):

        return {
            "section_id": section_id,
            "section_title": title,
            "lines": [],
            "subsections": []
        }

    def new_subsection(subsection_id, title):

        return {
            "subsection_id": subsection_id,
            "subsection_title": title,
            "lines": []
        }

    # Document header is section 0
    current_section = new_section(
        "0",
        "Document Header"
    )

    current_subsection = new_subsection(
        "0.0",
        "General"
    )

    subsection_counter = 0

    def close_subsection():

        nonlocal current_subsection

        if current_subsection is not None:
            if current_subsection["lines"]:
                current_section["subsections"].append(
                    current_subsection
                )

        current_subsection = None

    def close_section():

        nonlocal current_section

        if current_section is not None:

            close_subsection()

            if current_section["subsections"]:
                sections.append(current_section)

    for line, page in lines:

        heading = detect_heading(
            line,
            current_section_number
        )

        if heading:

            heading_type, number, title = heading

            if heading_type == "section":

                close_section()

                current_section_number = int(number)

                current_section = new_section(
                    number,
                    title
                )

                current_subsection = new_subsection(
                    f"{number}.0",
                    "General"
                )

                subsection_counter = 0

            elif heading_type == "subsection":

                close_subsection()

                subsection_counter += 1

                subsection_id = (
                    number
                    if number
                    else (
                        f"{current_section_number}."
                        f"{subsection_counter}"
                    )
                )

                current_subsection = new_subsection(
                    subsection_id,
                    title
                )

        if current_subsection is None:

            subsection_counter += 1

            current_subsection = new_subsection(
                f"{current_section['section_id']}."
                f"{subsection_counter}",
                "General"
            )

        current_subsection["lines"].append(
            (line, page)
        )

        current_section["lines"].append(
            (line, page)
        )

    close_section()

    return sections


# ============================================================
# 11. HELPER FUNCTIONS
# ============================================================

def get_text(line_records):

    return "\n".join(
        line for line, _ in line_records
    ).strip()


def get_page_range(line_records):

    pages = [
        page
        for _, page in line_records
        if page > 0
    ]

    if not pages:
        return 0, 0

    return min(pages), max(pages)


# ============================================================
# 12. INITIALIZE SEMANTIC CHUNKER
# ============================================================

semantic_splitter = SemanticChunker(
    embeddings=embedding_model,
    breakpoint_threshold_type="percentile",
    breakpoint_threshold_amount=SEMANTIC_THRESHOLD
)


# ============================================================
# 13. INITIALIZE TOKEN SPLITTER
# ============================================================

token_splitter = TokenTextSplitter(
    encoding_name="o200k_base",
    chunk_size=MAX_CHUNK_TOKENS,
    chunk_overlap=CHUNK_OVERLAP
)


# ============================================================
# 14. CREATE HIERARCHICAL SEMANTIC CHUNKS
# ============================================================

def create_hierarchical_chunks(
    hierarchy,
    metadata,
    document_key
):

    chunks = []
    parent_records = []
    subsection_records = []

    for section in hierarchy:

        section_id = section["section_id"]

        parent_id = (
            f"{document_key}_section_{section_id}"
        )

        section_text = get_text(
            section["lines"]
        )

        section_page_start, section_page_end = (
            get_page_range(section["lines"])
        )

        parent_records.append({
            "parent_id": parent_id,
            "document_key": document_key,
            "section_id": section_id,
            "section_title": section["section_title"],
            "content": section_text,
            "page_start": section_page_start,
            "page_end": section_page_end
        })

        for subsection in section["subsections"]:

            subsection_id = subsection["subsection_id"]

            subsection_key = (
                f"{parent_id}_subsection_{subsection_id}"
            )

            subsection_text = get_text(
                subsection["lines"]
            )

            if not subsection_text:
                continue

            page_start, page_end = get_page_range(
                subsection["lines"]
            )

            subsection_records.append({
                "subsection_id": subsection_key,
                "parent_id": parent_id,
                "document_key": document_key,
                "subsection_title":
                    subsection["subsection_title"],
                "content": subsection_text,
                "page_start": page_start,
                "page_end": page_end
            })

            base_metadata = {
                "document_id": metadata["document_id"],
                "document_version": metadata["version"],
                "edit_code": metadata["edit_code"],
                "effective_date": metadata["effective_date"],
                "document_title": metadata["title"],
                "file_name": metadata["file_name"],
                "is_synthetic": metadata["is_synthetic"],
                "document_key": document_key,
                "section_id": section_id,
                "section_title": section["section_title"],
                "subsection_id": subsection_id,
                "subsection_title":
                    subsection["subsection_title"],
                "parent_id": parent_id,
                "subsection_key": subsection_key,
                "page_start": page_start,
                "page_end": page_end
            }

            source_doc = Document(
                page_content=subsection_text,
                metadata=base_metadata
            )

            # Semantic splitting for large subsections.
            if count_tokens(subsection_text) > SEMANTIC_TRIGGER_TOKENS:

                semantic_docs = (
                    semantic_splitter.split_documents(
                        [source_doc]
                    )
                )

            else:
                semantic_docs = [source_doc]

            # Enforce maximum token size.
            child_docs = token_splitter.split_documents(
                semantic_docs
            )

            for chunk_index, chunk in enumerate(child_docs):

                chunk_id = (
                    f"{subsection_key}_chunk_{chunk_index}"
                )

                chunk.metadata.update({
                    "chunk_id": chunk_id,
                    "chunk_index": chunk_index,
                    "token_count": count_tokens(
                        chunk.page_content
                    ),
                    "chunking_strategy":
                        "hierarchical_semantic",
                    "embedding_model": EMBEDDING_MODEL
                })

                chunks.append(chunk)

    return chunks, parent_records, subsection_records


# ============================================================
# 15. CHECK DOCUMENT HASH
# ============================================================

def is_document_unchanged(document_key, file_hash):

    with sqlite3.connect(SQLITE_DB) as conn:

        row = conn.execute(
            """
            SELECT file_hash
            FROM documents
            WHERE document_key = ?
            """,
            (document_key,)
        ).fetchone()

    return (
        row is not None
        and row[0] == file_hash
    )


# ============================================================
# 16. SAVE METADATA AND PARENT CONTENT
# ============================================================

def save_metadata(
    document_key,
    metadata,
    parents,
    subsections,
    chunks
):

    with sqlite3.connect(SQLITE_DB) as conn:

        conn.execute(
            "DELETE FROM chunks WHERE document_key = ?",
            (document_key,)
        )

        conn.execute(
            "DELETE FROM subsections WHERE document_key = ?",
            (document_key,)
        )

        conn.execute(
            "DELETE FROM parent_sections WHERE document_key = ?",
            (document_key,)
        )

        conn.execute(
            """
            INSERT OR REPLACE INTO documents
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                document_key,
                metadata["document_id"],
                metadata["version"],
                metadata["edit_code"],
                metadata["effective_date"],
                metadata["title"],
                metadata["file_path"],
                metadata["file_hash"],
                datetime.now(timezone.utc).isoformat()
            )
        )

        conn.executemany(
            """
            INSERT INTO parent_sections
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    p["parent_id"],
                    p["document_key"],
                    p["section_id"],
                    p["section_title"],
                    p["content"],
                    p["page_start"],
                    p["page_end"]
                )
                for p in parents
            ]
        )

        conn.executemany(
            """
            INSERT INTO subsections
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    s["subsection_id"],
                    s["parent_id"],
                    s["document_key"],
                    s["subsection_title"],
                    s["content"],
                    s["page_start"],
                    s["page_end"]
                )
                for s in subsections
            ]
        )

        conn.executemany(
            """
            INSERT INTO chunks
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    c.metadata["chunk_id"],
                    document_key,
                    c.metadata["parent_id"],
                    c.metadata["subsection_key"],
                    c.metadata["chunk_index"],
                    c.metadata["token_count"]
                )
                for c in chunks
            ]
        )


# ============================================================
# 17. PROCESS ONE SOP
# ============================================================

def process_sop(file_path, vector_store):

    print(f"\nProcessing: {file_path.name}")

    raw_docs = load_document(file_path)

    cleaned_docs = []

    for i, doc in enumerate(raw_docs):

        cleaned = clean_text(doc.page_content)

        if not cleaned:
            continue

        page_number = (
            doc.metadata.get("page", i) + 1
            if file_path.suffix.lower() == ".pdf"
            else 0
        )

        cleaned_docs.append(
            Document(
                page_content=cleaned,
                metadata={"page_number": page_number}
            )
        )

    if not cleaned_docs:
        raise ValueError("No readable text found")

    full_text = "\n\n".join(
        d.page_content for d in cleaned_docs
    )

    metadata = extract_metadata(
        full_text,
        file_path
    )

    for field in ["document_id", "version", "edit_code"]:

        if not metadata.get(field):
            raise ValueError(
                f"Missing required metadata: {field}"
                )

    document_key = (
        f"{metadata['document_id']}_v{metadata['version']}"
    )

    if is_document_unchanged(
        document_key,
        metadata["file_hash"]
    ):
        print("SKIPPED: Document unchanged")
        return "skipped"

    hierarchy = build_hierarchy(
        cleaned_docs,
        metadata
    )

    chunks, parents, subsections = (
        create_hierarchical_chunks(
            hierarchy,
            metadata,
            document_key
        )
    )

    if not chunks:
        raise ValueError("No chunks generated")

    # Get previously indexed chunk IDs.
    with sqlite3.connect(SQLITE_DB) as conn:

        old_ids = [
            row[0]
            for row in conn.execute(
                """
                SELECT chunk_id FROM chunks
                WHERE document_key = ?
                """,
                (document_key,)
            )
        ]

    # Replace previous vectors for this SOP/version.
    if old_ids:
        vector_store.delete(ids=old_ids)

    # OpenAI embeddings are generated automatically
    # when documents are added to Pinecone.
    vector_store.add_documents(
        documents=chunks,
        ids=[
            chunk.metadata["chunk_id"]
            for chunk in chunks
        ]
    )

    save_metadata(
        document_key,
        metadata,
        parents,
        subsections,
        chunks
    )

    print(f"SOP: {metadata['document_id']}")
    print(f"Version: {metadata['version']}")
    print(f"Edit Code: {metadata['edit_code']}")
    print(f"Sections: {len(hierarchy)}")
    print(f"Subsections: {len(subsections)}")
    print(f"Chunks: {len(chunks)}")
    print("SUCCESS")

    return "success"


# ============================================================
# 18. PROCESS MULTIPLE SOP DOCUMENTS
# ============================================================

def process_multiple_sops(folder_path):

    folder = Path(folder_path)

    if not folder.exists():
        raise FileNotFoundError(folder)

    files = sorted(
        f for f in folder.rglob("*")
        if f.is_file()
        and f.suffix.lower() in {".pdf", ".docx"}
    )

    print("=" * 55)
    print("INTELLIGENT CLAIMS PROCESSING")
    print("HIERARCHICAL SEMANTIC SOP INGESTION")
    print("=" * 55)

    print(f"Documents found: {len(files)}")

    if not files:
        return

    initialize_database()

    vector_store = initialize_pinecone()

    successful = 0
    skipped = 0
    failed = 0

    for file_path in files:

        try:

            result = process_sop(
                file_path,
                vector_store
            )

            if result == "success":
                successful += 1

            elif result == "skipped":
                skipped += 1

        except Exception as error:

            failed += 1

            print(f"FAILED: {file_path.name}")
            print(f"Reason: {error}")

    print("\n" + "=" * 55)
    print("PROCESSING SUMMARY")
    print("=" * 55)

    print(f"Total: {len(files)}")
    print(f"Successful: {successful}")
    print(f"Skipped: {skipped}")
    print(f"Failed: {failed}")


# ============================================================
# 19. MAIN
# ============================================================

if __name__ == "__main__":

    process_multiple_sops(
        DOCUMENT_FOLDER
    )