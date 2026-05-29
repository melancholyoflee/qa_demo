import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from supabase import create_client


load_dotenv()

MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
)
CSV_PATH = Path(os.getenv("QA_CSV_PATH", "QA.csv"))
BATCH_SIZE = int(os.getenv("INGEST_BATCH_SIZE", "20"))


def require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing environment variable: {name}")
    return value


def read_qa_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")

    df = pd.read_csv(path, encoding="utf-8-sig")
    expected = {"no", "question", "answer"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {', '.join(sorted(missing))}")

    df = df[["no", "question", "answer"]].copy()
    df["no"] = df["no"].astype(int)
    df["question"] = df["question"].astype(str).str.strip()
    df["answer"] = df["answer"].astype(str).str.strip()
    df = df[(df["question"] != "") & (df["answer"] != "")]
    return df


def chunked(items: list[dict], size: int):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def main() -> None:
    supabase_url = require_env("SUPABASE_URL")
    supabase_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY") or require_env("SUPABASE_ANON_KEY")
    supabase = create_client(supabase_url, supabase_key)

    df = read_qa_csv(CSV_PATH)
    model = SentenceTransformer(MODEL_NAME)

    embeddings = model.encode(
        df["question"].tolist(),
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    rows = []
    for record, embedding in zip(df.to_dict("records"), embeddings):
        rows.append(
            {
                "no": record["no"],
                "question": record["question"],
                "answer": record["answer"],
                "embedding": embedding.tolist(),
            }
        )

    for batch in chunked(rows, BATCH_SIZE):
        supabase.table("qa_items").upsert(batch, on_conflict="no").execute()

    print(f"Imported {len(rows)} QA rows into Supabase.")


if __name__ == "__main__":
    main()
