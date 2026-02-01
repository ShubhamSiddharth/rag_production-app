import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai.errors import ClientError
from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter

load_dotenv()

client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
EMBED_MODEL = "models/text-embedding-004"
EMBED_DIM = 768

splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=200)


def load_and_chunk_pdf(path: str):
    try:
        docs = PDFReader().load_data(file=path)
        texts = [d.text for d in docs if getattr(d, "text", None)]
        chunks = []
        for t in texts:
            chunks.extend(splitter.split_text(t))
        return chunks
    except Exception as e:
        print(f"Error loading PDF {path}: {e}")
        return []


def embed_texts(texts: list[str]) -> list[list[float]]:
    embeddings = []
    batch_size = 10

    if not texts:
        return []

    total_batches = (len(texts) + batch_size - 1) // batch_size
    print(f"Starting embedding for {len(texts)} chunks in {total_batches} batches...")

    for i in range(0, len(texts), batch_size):
        batch = texts[i: i + batch_size]
        current_batch = (i // batch_size) + 1

        while True:
            try:
                print(f"Processing batch {current_batch}/{total_batches}...")

                result = client.models.embed_content(
                    model=EMBED_MODEL,
                    contents=batch,
                    config={"task_type": "retrieval_document"}
                )

                batch_embeddings = [e.values for e in result.embeddings]
                embeddings.extend(batch_embeddings)
                print("Success. Cooling down for 5s...")
                time.sleep(5)
                break

            except ClientError as e:
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                    print(f"Rate Limit Hit (429). Pausing for 60 seconds to clear sliding window...")
                    time.sleep(70)
                    print("Resuming...")
                else:
                    print(f"Critical API Error: {e}")
                    raise e
            except Exception as e:
                print(f"Unexpected error: {e}")
                raise e

    return embeddings