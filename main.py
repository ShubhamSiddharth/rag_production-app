import matplotlib
matplotlib.use('Agg')
import datetime
import logging
from fastapi import FastAPI
import inngest.fast_api
from dotenv import load_dotenv
import uuid
from data_loader import load_and_chunk_pdf, embed_texts, client
from vector_db import QdrantStorage
from custom_types import RAGSearchResult, RAGUpsertResult, RAGChunkAndSrc

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("uvicorn")

inngest_client = inngest.Inngest(
    app_id="rag_app",
    logger=logger,
    is_production=False,
)


@inngest_client.create_function(
    fn_id="RAG: Ingest PDF",
    trigger=inngest.TriggerEvent(event="rag/ingest_pdf")
)
async def rag_ingest_pdf(ctx: inngest.Context):
    def _load():
        pdf_path = ctx.event.data["pdf_path"]
        source_id = ctx.event.data.get("source_id", pdf_path)
        chunks = load_and_chunk_pdf(pdf_path)
        return RAGChunkAndSrc(chunks=chunks, source_id=source_id).model_dump()

    def _upsert(data: dict):
        chunks = data["chunks"]
        source_id = data["source_id"]

        if not chunks:
            print(f"WARNING: No text found in {source_id}. Skipping upsert.")
            return RAGUpsertResult(ingest=0).model_dump()

        vecs = embed_texts(chunks)

        if not vecs:
            return RAGUpsertResult(ingest=0).model_dump()

        ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{i}")) for i in range(len(chunks))]
        payloads = [{"source": source_id, "text": chunks[i]} for i in range(len(chunks))]

        QdrantStorage().upsert(ids, vecs, payloads)

        return RAGUpsertResult(ingest=len(chunks)).model_dump()

    chunk_and_src_dict = await ctx.step.run("load-and-chunk", _load)
    ingested = await ctx.step.run("embed-and-upsert", lambda: _upsert(chunk_and_src_dict))
    return ingested


@inngest_client.create_function(
    fn_id="RAG: Query PDF",
    trigger=inngest.TriggerEvent(event="rag/query_pdf_ai"),
    throttle=inngest.Throttle(
        limit=1,
        period=datetime.timedelta(seconds=5),
        key="event.data.user_id",
        burst=2,
      ),
    rate_limit=inngest.RateLimit(
        limit=1,
        period=datetime.timedelta(hours=4),
        key="event.data.source_id",
      ),
)
async def rag_query_pdf_ai(ctx: inngest.Context):
    # FIX 1: Return Dict (Not Pydantic Object)
    def _search(question: str, top_k: int = 5):
        query_vec = embed_texts([question])[0]
        store = QdrantStorage()
        found = store.search(query_vec, top_k)
        return RAGSearchResult(contexts=found["contexts"], sources=found["sources"]).model_dump()

    question = ctx.event.data["question"]
    top_k = int(ctx.event.data.get("top_k", 5))

    found = await ctx.step.run("embed-and-search", lambda: _search(question, top_k))

    context_list = found["contexts"]
    sources = found["sources"]

    def _generate_answer(contexts, user_q):
        context_block = "\n\n".join(f"- {c}" for c in contexts)
        prompt = (
            "Use the following context to answer the question.\n\n"
            f"Context:\n{context_block}\n\n"
            f"Question: {user_q}\n"
            "Answer concisely using the context above."
            "If you do not know the answer, say 'I don't know.'"
            "If the question is not related to the context, politely decline to answer.\n"
        )

        response = client.models.generate_content(
            model="gemini-3-flash-preview",
            contents=prompt
        )
        return response.text

    answer = await ctx.step.run("generate-answer", lambda: _generate_answer(context_list, question))

    return {
        "answer": answer,
        "sources": sources,
        "num_context": len(context_list)
    }


app = FastAPI()
inngest.fast_api.serve(app, inngest_client, [rag_ingest_pdf, rag_query_pdf_ai])