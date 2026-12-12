from functools import lru_cache
import chromadb
from sentence_transformers import SentenceTransformer
from ingest import MODELS, DB_PATH
from chunkers import slug


@lru_cache(maxsize=None)
def get_model(name):
    return SentenceTransformer(MODELS[name])


@lru_cache(maxsize=None)
def get_collection(strategy, model_name):
    return chromadb.PersistentClient(path=DB_PATH).get_collection(f"tarot_{strategy}_{model_name}")


def naive(strategy, model_name, query, k=5, where=None):
    #semantic top-k - returns a list of (id, text, metadata)
    emb = get_model(model_name).encode([query], normalize_embeddings=True).tolist()
    res = get_collection(strategy, model_name).query(query_embeddings=emb, n_results=k, where=where)
    return list(zip(res["ids"][0], res["documents"][0], res["metadatas"][0]))


def metadata_filtered(strategy, model_name, query, k=5, card=None, orientation=None, type=None):
    #exact lookup for a known card, semantic search restricted to a chunk type ohterwise
    if card and orientation:
        res = get_collection(strategy, model_name).get(ids=[f"card::{slug(card)}::{orientation}"])
        return list(zip(res["ids"], res["documents"], res["metadatas"]))
    return naive(strategy, model_name, query, k, where={"type": type} if type else None)

# ---- added in week 10: hybrid (BM25 + dense) ----
import re


@lru_cache(maxsize=None)
def _bm25(strategy, model_name):
    """BM25 index over all chunks of a collection (built once, in memory)."""
    from rank_bm25 import BM25Okapi
    data = get_collection(strategy, model_name).get()
    tokens = [_tokens(d) for d in data["documents"]]
    return {"bm25": BM25Okapi(tokens), "ids": data["ids"], "docs": data["documents"], "metas": data["metadatas"]}


def _tokens(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def _match(where, meta):
    if not where or "type" not in where:
        return True
    t = where["type"]
    return meta.get("type") in t["$in"] if isinstance(t, dict) else meta.get("type") == t


def hybrid(strategy, model_name, query, k=5, where=None, pool=20):
    """Dense top-k and BM25 top-k, merged with reciprocal rank fusion. Same return format as naive()."""
    dense = naive(strategy, model_name, query, pool, where=where)
    idx = _bm25(strategy, model_name)
    scores = idx["bm25"].get_scores(_tokens(query))
    sparse = []
    for i in sorted(range(len(scores)), key=lambda i: -scores[i]):
        if scores[i] <= 0 or len(sparse) >= pool:
            break
        if _match(where, idx["metas"][i]):
            sparse.append((idx["ids"][i], idx["docs"][i], idx["metas"][i]))
    fused = {}
    for ranking in (dense, sparse):
        for rank, item in enumerate(ranking, 1):
            fused.setdefault(item[0], [0.0, item])[0] += 1 / (60 + rank)
    return [item for _, item in sorted(fused.values(), key=lambda x: -x[0])[:k]]