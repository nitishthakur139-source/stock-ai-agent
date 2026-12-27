"""
ingest_books.py
----------------
Persistent ChromaDB knowledge-base manager for StockAI.

* Stores embeddings at `./book_knowledge_db` (collection: `stock_market_books`).
* Pre-seeds six core investing frameworks (Graham, O'Neil, Minervini, Murphy,
  Lynch, and Marks).
* Automatically extracts, chunks (1,000 words with 150-word overlap via pypdf),
  and indexes any PDF files placed in `./books/`, skipping already-indexed files.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path
from typing import Any

import chromadb
from pypdf import PdfReader

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_DIR = BASE_DIR / "book_knowledge_db"
DEFAULT_BOOKS_DIR = BASE_DIR / "books"
COLLECTION_NAME = "stock_market_books"
CHUNK_WORDS = 1000
CHUNK_OVERLAP_WORDS = 150
BATCH_SIZE = 64

CORE_FRAMEWORKS: list[dict[str, str]] = [
    {
        "id": "core_graham_intelligent_investor",
        "source": "The Intelligent Investor (Core Framework)",
        "author": "Benjamin Graham",
        "framework": "Defensive & Enterprising Value",
        "category": "value",
        "text": (
            "Benjamin Graham — The Intelligent Investor (Value & Margin of Safety Framework): "
            "Always demand a substantial margin of safety between intrinsic value and market price "
            "before buying. Treat a stock as a fractional ownership stake in a real business, not "
            "a ticker symbol, and treat Mr. Market's mood swings as opportunities rather than guides. "
            "Balance-sheet quality rules: favor companies with low debt-to-equity (conservatively "
            "long-term debt below net current assets or low leverage relative to equity), strong "
            "short-term liquidity with a current ratio > 1.5 (ideally >= 2.0 for defensive industrial "
            "issuers), positive and stable multi-year earnings, and consistent profitability. "
            "Valuation discipline: prefer conservative P/E (historically <= 15 on normalized trailing "
            "earnings) and conservative price-to-book P/B (historically <= 1.5, or the Graham rule of "
            "thumb that P/E * P/B <= 22.5). Penalize speculative valuations where high multiples "
            "price in perfection and leave no cushion for execution errors or macro downturns. "
            "Never confuse a great company with a great stock at any price; prioritize protection of "
            "principal before seeking superior returns."
        ),
    },
    {
        "id": "core_oneil_how_to_make_money",
        "source": "How to Make Money in Stocks (Core Framework)",
        "author": "William J. O'Neil",
        "framework": "CAN SLIM Growth & Momentum",
        "category": "growth_momentum",
        "text": (
            "William J. O'Neil — How to Make Money in Stocks (CAN SLIM Framework): "
            "C = Current quarterly EPS growth of at least 25% (accelerating vs prior quarters) "
            "supported by strong revenue growth. "
            "A = Annual earnings growth of 25%+ over the past 3–5 years with strong ROE (>= 17%). "
            "N = New products, new management, new catalysts, or new price highs emerging from a "
            "sound consolidation base. "
            "S = Supply and demand: buy breakouts out of proper bases on heavy institutional volume "
            "at least 40–50% above the 50-day average daily volume. "
            "L = Leader or laggard: focus on top relative-strength leaders in leading industries, "
            "never cheap laggards hoping for a rebound. "
            "I = Institutional sponsorship from quality funds accumulating shares. "
            "M = Market direction: align position sizing with the broad market uptrend and raise "
            "cash when distribution days cluster. "
            "Risk rule: cut every loss strictly at 7–8% below the purchase price without exception "
            "to prevent catastrophic drawdowns and protect compounding capital. Never average down "
            "on losing growth positions."
        ),
    },
    {
        "id": "core_minervini_trade_like_wizard",
        "source": "Trade Like a Stock Market Wizard (Core Framework)",
        "author": "Mark Minervini",
        "framework": "SEPA / Stage 2 Trend Template",
        "category": "growth_momentum",
        "text": (
            "Mark Minervini — Trade Like a Stock Market Wizard (Stage 2 Trend Template & SEPA): "
            "Only buy stocks in a confirmed Stage 2 advancing uptrend—never catch falling knives in "
            "Stage 4 downtrends. Core Trend Template conditions: "
            "(1) Current price is above both the 150-day and 200-day simple moving averages (SMAs). "
            "(2) The 150-day SMA is above the 200-day SMA. "
            "(3) The 200-day SMA is trending upward for at least 1 month (preferably 4–5 months). "
            "(4) The 50-day SMA is above both the 150-day and 200-day SMAs. "
            "(5) Current price is above the 50-day SMA (for optimal breakout timing). "
            "(6) Current price is at least 25–30% above its 52-week low. "
            "(7) Current price is within 25% of its 52-week high (the closer to a new high, the "
            "stronger the institutional accumulation and lower the overhead supply). "
            "(8) Strong relative strength compared to the broader market. "
            "Combine tight Volatility Contraction Patterns (VCP) with accelerating EPS, sales, and "
            "margin expansion. Manage risk asymmetrically with tight stops below pivot support so "
            "average winners are at least 2–3x average losers."
        ),
    },
    {
        "id": "core_murphy_technical_analysis",
        "source": "Technical Analysis of the Financial Markets (Core Framework)",
        "author": "John J. Murphy",
        "framework": "Classical Technical Analysis",
        "category": "technical",
        "text": (
            "John J. Murphy — Technical Analysis of the Financial Markets: "
            "Market action discounts everything, prices move in trends, and history repeats. "
            "Moving-average crossovers: track the 20-day (short-term), 50-day (intermediate-term), "
            "and 200-day (long-term) SMAs. Bullish alignment occurs when price > SMA 20 > SMA 50 > "
            "SMA 200; a Golden Cross (SMA 50 crossing above SMA 200) signals long-term trend "
            "strengthening, while a Death Cross (SMA 50 below SMA 200) warns of primary weakness. "
            "RSI-14 (Wilder): readings above 70 indicate overbought momentum (risk of pullback or "
            "strong-trend persistence), while readings below 30 indicate oversold conditions. "
            "Watch for bullish/bearish RSI divergences against price highs and lows as early "
            "reversal clues. "
            "MACD (12, 26, 9): monitor MACD line vs signal line crossovers and histogram shifts "
            "around the zero line—rising histogram bars confirm building bullish momentum; "
            "declining histogram bars warn of fading momentum. "
            "Volume confirms trend: healthy rallies expand volume on up days and contract on "
            "pullbacks. Always anchor protective stop-loss levels below meaningful support zones, "
            "moving averages, or volatility buffers (such as ATR multiples)."
        ),
    },
    {
        "id": "core_lynch_one_up_on_wall_street",
        "source": "One Up On Wall Street (Core Framework)",
        "author": "Peter Lynch",
        "framework": "GARP (Growth at a Reasonable Price)",
        "category": "value",
        "text": (
            "Peter Lynch — One Up On Wall Street (GARP & Stock Categories): "
            "Classify every stock into one of six categories before valuing it: Slow Growers, "
            "Stalwarts, Fast Growers, Cyclicals, Turnarounds, or Asset Plays. "
            "Valuation benchmark: Growth at a Reasonable Price (GARP) focuses on the PEG ratio "
            "(P/E divided by annual earnings growth rate). A PEG near or below 1.0 suggests the "
            "stock may be fairly valued to attractively undervalued relative to its growth; a "
            "PEG >= 2.0 generally signals overpaying unless growth quality is exceptional. "
            "Inspect the balance sheet closely: verify net cash per share, manageable debt levels, "
            "and durable operating and net profit margins—rising margins often create operating "
            "leverage when revenue grows. "
            "Know what you own and why you own it in a two-minute story anchored to real "
            "earnings drivers rather than hype. Avoid 'diworsification' and whisper stocks with "
            "no earnings. For cyclicals, beware that a low P/E near peak cycle earnings can be a "
            "value trap, while a high P/E near trough earnings can mark a recovery."
        ),
    },
    {
        "id": "core_marks_most_important_thing",
        "source": "The Most Important Thing (Core Framework)",
        "author": "Howard Marks",
        "framework": "Second-Level Thinking & Risk Control",
        "category": "risk",
        "text": (
            "Howard Marks — The Most Important Thing (Second-Level Thinking & Downside Risk Control): "
            "First-level thinking says 'It is a good company, let's buy the stock.' Second-level "
            "thinking asks: 'What is the consensus expecting, how much optimism is already priced in, "
            "what could go wrong, and how asymmetric is the risk/reward from today's price?' "
            "Risk is NOT simply volatility—true risk is the probability of permanent capital loss. "
            "The riskiest investments occur when investor euphoria drives prices far above intrinsic "
            "value and consensus believes 'there is no risk.' Conversely, exceptional bargains appear "
            "during pessimism when downside is well-compensated. "
            "Audit every thesis for consensus crowding, balance-sheet fragility, margin mean-reversion, "
            "regulatory or competitive disruption, valuation compression risk, and behavioral bias. "
            "Acknowledge uncertainty and market cycles: you cannot predict the macro future with "
            "certainty, but you can prepare portfolios through position sizing, diversification, "
            "clear invalidation triggers, and humility."
        ),
    },
]


def _file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def get_chroma_client(db_dir: str | Path = DEFAULT_DB_DIR) -> chromadb.PersistentClient:
    """Return a persistent ChromaDB client rooted at `db_dir`."""
    resolved = Path(db_dir)
    resolved.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(resolved))


def get_collection(
    db_dir: str | Path = DEFAULT_DB_DIR,
    collection_name: str = COLLECTION_NAME,
    auto_seed: bool = True,
):
    """Open (or create) the persistent book-knowledge collection and optionally pre-seed."""
    client = get_chroma_client(db_dir)
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    if auto_seed:
        seed_core_frameworks(collection)
    return collection


def seed_core_frameworks(collection=None, db_dir: str | Path = DEFAULT_DB_DIR) -> int:
    """Idempotently seed the six core investing frameworks into ChromaDB.

    Returns the number of core framework entries newly inserted.
    """
    if collection is None:
        collection = get_collection(db_dir=db_dir, auto_seed=False)

    existing = collection.get(ids=[item["id"] for item in CORE_FRAMEWORKS], include=[])
    existing_ids = set(existing.get("ids") or [])

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []

    for item in CORE_FRAMEWORKS:
        if item["id"] in existing_ids:
            continue
        ids.append(item["id"])
        documents.append(item["text"])
        metadatas.append(
            {
                "source": item["source"],
                "author": item["author"],
                "framework": item["framework"],
                "category": item["category"],
                "kind": "core_framework",
                "chunk_index": 0,
            }
        )

    if ids:
        collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
        logger.info("Seeded %d core investing framework(s) into '%s'.", len(ids), collection.name)
    return len(ids)


def chunk_words(
    text: str,
    chunk_size: int = CHUNK_WORDS,
    overlap: int = CHUNK_OVERLAP_WORDS,
) -> list[str]:
    """Split text into overlapping word chunks (default: 1000 words, 150-word overlap)."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and strictly less than chunk_size")

    words = text.split()
    if not words:
        return []

    chunks: list[str] = []
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        slice_words = words[start : start + chunk_size]
        if not slice_words:
            break
        chunks.append(" ".join(slice_words))
        if start + chunk_size >= len(words):
            break
    return chunks


def extract_pdf_text(pdf_path: Path) -> str:
    """Extract concatenated text from all pages of a PDF using pypdf."""
    reader = PdfReader(str(pdf_path))
    pages: list[str] = []
    for page in reader.pages:
        try:
            page_text = page.extract_text() or ""
        except Exception as exc:
            logger.warning("Skipping unreadable page in %s: %s", pdf_path.name, exc)
            page_text = ""
        if page_text.strip():
            pages.append(page_text.strip())
    return "\n\n".join(pages)


def _get_indexed_identifiers(collection) -> tuple[set[str], set[str]]:
    """Return (indexed_sources, indexed_hashes) currently stored in the collection."""
    indexed_sources: set[str] = set()
    indexed_hashes: set[str] = set()
    data = collection.get(include=["metadatas"])
    for meta in data.get("metadatas") or []:
        if not meta:
            continue
        source = meta.get("source")
        file_hash = meta.get("file_hash")
        if source:
            indexed_sources.add(str(source))
        if file_hash:
            indexed_hashes.add(str(file_hash))
    return indexed_sources, indexed_hashes


def ingest_pdf_file(
    pdf_path: str | Path,
    db_dir: str | Path = DEFAULT_DB_DIR,
    collection=None,
    chunk_size: int = CHUNK_WORDS,
    overlap: int = CHUNK_OVERLAP_WORDS,
) -> dict[str, Any]:
    """Extract, chunk, and index a single PDF into ChromaDB, skipping if already indexed."""
    path = Path(pdf_path)
    if not path.exists() or path.suffix.lower() != ".pdf":
        return {
            "file": path.name,
            "status": "error",
            "chunks_added": 0,
            "message": f"Not a valid PDF file: {path}",
        }

    if collection is None:
        collection = get_collection(db_dir=db_dir, auto_seed=True)

    file_hash = _file_sha256(path)
    indexed_sources, indexed_hashes = _get_indexed_identifiers(collection)

    if path.name in indexed_sources or file_hash in indexed_hashes:
        return {
            "file": path.name,
            "status": "skipped",
            "chunks_added": 0,
            "message": "Already indexed in ChromaDB.",
        }

    raw_text = extract_pdf_text(path)
    if not raw_text.strip():
        return {
            "file": path.name,
            "status": "empty",
            "chunks_added": 0,
            "message": "No extractable text found (possibly a scanned image PDF).",
        }

    chunks = chunk_words(raw_text, chunk_size=chunk_size, overlap=overlap)
    short_hash = file_hash[:12]

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []

    for idx, chunk in enumerate(chunks):
        ids.append(f"pdf_{short_hash}_{idx:05d}")
        documents.append(chunk)
        metadatas.append(
            {
                "source": path.name,
                "author": path.stem.replace("_", " ").replace("-", " ").title(),
                "framework": "Uploaded PDF Book",
                "category": "book_pdf",
                "kind": "pdf_chunk",
                "chunk_index": idx,
                "total_chunks": len(chunks),
                "file_hash": file_hash,
            }
        )

    for start in range(0, len(ids), BATCH_SIZE):
        end = start + BATCH_SIZE
        collection.upsert(
            ids=ids[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
        )

    return {
        "file": path.name,
        "status": "indexed",
        "chunks_added": len(chunks),
        "message": f"Indexed {len(chunks)} chunk(s) ({chunk_size}w/{overlap}w overlap).",
    }


def ingest_books_directory(
    books_dir: str | Path = DEFAULT_BOOKS_DIR,
    db_dir: str | Path = DEFAULT_DB_DIR,
    chunk_size: int = CHUNK_WORDS,
    overlap: int = CHUNK_OVERLAP_WORDS,
) -> dict[str, Any]:
    """Seed core frameworks and ingest all new PDF files found in `books_dir`."""
    bdir = Path(books_dir)
    bdir.mkdir(parents=True, exist_ok=True)

    collection = get_collection(db_dir=db_dir, auto_seed=False)
    seeded_count = seed_core_frameworks(collection=collection)

    results: list[dict[str, Any]] = []
    pdf_files = sorted(bdir.glob("*.pdf"), key=lambda p: p.name.lower())
    for pdf_path in pdf_files:
        results.append(
            ingest_pdf_file(
                pdf_path=pdf_path,
                db_dir=db_dir,
                collection=collection,
                chunk_size=chunk_size,
                overlap=overlap,
            )
        )

    return {
        "db_dir": str(Path(db_dir).resolve()),
        "books_dir": str(bdir.resolve()),
        "collection": COLLECTION_NAME,
        "core_frameworks_seeded": seeded_count,
        "total_documents": collection.count(),
        "files_processed": results,
    }


def list_indexed_sources(db_dir: str | Path = DEFAULT_DB_DIR) -> list[dict[str, Any]]:
    """Return a summary of all indexed sources and chunk counts in ChromaDB."""
    collection = get_collection(db_dir=db_dir, auto_seed=True)
    data = collection.get(include=["metadatas"])
    summary: dict[str, dict[str, Any]] = {}

    for meta in data.get("metadatas") or []:
        if not meta:
            continue
        source = str(meta.get("source", "Unknown"))
        if source not in summary:
            summary[source] = {
                "source": source,
                "author": str(meta.get("author", "Unknown")),
                "framework": str(meta.get("framework", "")),
                "kind": str(meta.get("kind", "pdf_chunk")),
                "chunks": 0,
            }
        summary[source]["chunks"] += 1

    return sorted(
        summary.values(),
        key=lambda item: (0 if item["kind"] == "core_framework" else 1, item["source"].lower()),
    )


def _keyword_fallback_rules(query_text: str, n_results: int = 5) -> list[dict[str, Any]]:
    """Fallback scorer over the 6 core investing frameworks if ChromaDB embeddings fail."""
    query_terms = {w.lower() for w in query_text.replace("/", " ").replace("-", " ").split() if len(w) > 2}
    scored: list[tuple[int, dict[str, str]]] = []
    for item in CORE_FRAMEWORKS:
        hay = f"{item['source']} {item['author']} {item['framework']} {item['text']}".lower()
        score = sum(1 for term in query_terms if term in hay)
        scored.append((score, item))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [
        {
            "source": item["source"],
            "author": item["author"],
            "framework": item["framework"],
            "kind": "core_framework",
            "chunk_index": 0,
            "distance": None,
            "content": item["text"],
        }
        for _, item in scored[:n_results]
    ]


def query_book_rules(
    query_text: str,
    n_results: int = 5,
    db_dir: str | Path = DEFAULT_DB_DIR,
) -> list[dict[str, Any]]:
    """Retrieve the top `n_results` relevant investing rules/excerpts from ChromaDB."""
    try:
        collection = get_collection(db_dir=db_dir, auto_seed=True)
        total = collection.count()
        if total == 0:
            return _keyword_fallback_rules(query_text, n_results=n_results)

        k = min(n_results, total)
        results = collection.query(
            query_texts=[query_text],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )

        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        dists = (results.get("distances") or [[]])[0]

        formatted: list[dict[str, Any]] = []
        for doc, meta, dist in zip(docs, metas, dists):
            meta = meta or {}
            formatted.append(
                {
                    "source": str(meta.get("source", "Unknown")),
                    "author": str(meta.get("author", "Unknown")),
                    "framework": str(meta.get("framework", "")),
                    "kind": str(meta.get("kind", "core_framework")),
                    "chunk_index": meta.get("chunk_index", 0),
                    "distance": round(float(dist), 4) if dist is not None else None,
                    "content": str(doc),
                }
            )
        return formatted
    except Exception as exc:
        logger.warning("ChromaDB query failed (%s); falling back to core framework matching.", exc)
        return _keyword_fallback_rules(query_text, n_results=n_results)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(
        description="Seed core investing frameworks and index PDF books into ChromaDB."
    )
    parser.add_argument(
        "--books-dir",
        default=str(DEFAULT_BOOKS_DIR),
        help="Directory containing PDF books to ingest (default: ./books).",
    )
    parser.add_argument(
        "--db-dir",
        default=str(DEFAULT_DB_DIR),
        help="Persistent ChromaDB storage directory (default: ./book_knowledge_db).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all currently indexed sources and exit.",
    )
    args = parser.parse_args()

    if args.list:
        sources = list_indexed_sources(db_dir=args.db_dir)
        print(f"Indexed sources in '{COLLECTION_NAME}' ({args.db_dir}):")
        for item in sources:
            print(
                f"  - [{item['kind']}] {item['source']} "
                f"({item['author']}) — {item['chunks']} chunk(s)"
            )
        return

    report = ingest_books_directory(books_dir=args.books_dir, db_dir=args.db_dir)
    print(f"Collection : {report['collection']} ({report['db_dir']})")
    print(f"Core seeded: {report['core_frameworks_seeded']} new framework(s)")
    print(f"Total docs : {report['total_documents']} chunk(s)")
    if not report["files_processed"]:
        print(f"No PDF files found in {report['books_dir']}.")
    else:
        print("PDF ingestion summary:")
        for entry in report["files_processed"]:
            print(f"  - {entry['file']}: [{entry['status']}] {entry['message']}")


if __name__ == "__main__":
    main()
