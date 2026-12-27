# Investing Books Directory

Drop PDF investing books into this folder (`./books/`).
Run `python ingest_books.py` (or upload via the Streamlit dashboard / mobile PWA) to extract, chunk (1000 words with 150-word overlap), and index them into `./book_knowledge_db` (`stock_market_books` collection). Already-indexed files are skipped automatically.
