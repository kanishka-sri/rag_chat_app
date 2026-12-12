# Chat With Your Documents (RAG)

A Streamlit app that answers questions about an uploaded PDF using
Retrieval-Augmented Generation (RAG). Built for Codomax Digital Solutions,
Module 04: RAG, Embeddings & Vector Databases.

## Why RAG?
Language models can hallucinate, because they only know their training data.
RAG reduces this by first retrieving the relevant parts of a document and then
asking the model to answer using only those parts.

## Pipeline
Document -> Chunking -> Embeddings -> Vector store -> Retrieval -> LLM -> Answer

1. **Document:** text is extracted from the uploaded PDF with pypdf.
2. **Chunking:** the text is split into overlapping chunks (default 500 characters, 100 overlap).
3. **Embeddings:** each chunk is converted to a vector with gemini-embedding-001.
4. **Vector store:** vectors are kept in memory (Streamlit session state).
5. **Retrieval:** the question is embedded and compared with every chunk using cosine similarity.
6. **LLM:** the best chunks and the question are sent to Gemini, which answers using only that context.

## Features
- PDF upload and text extraction
- Adjustable chunk size, overlap, number of chunks and minimum match score
- Answers grounded in the retrieved chunks only
- Says "I don't know" when no chunk passes the minimum match score
- "Sources and scores" box that shows which chunks were used
- Friendly messages for API errors (429 quota, 503 busy, 404 model not found)
- API key kept out of the code (.env locally, secrets when deployed)

## What I tested
Test document: my own Module 01 learning notes (2 pages, 6 chunks at the default settings).

- In a Colab prototype with the all-MiniLM-L6-v2 embedding model, retrieval returned the correct chunk for questions about context windows, hallucinations and application architecture.
- In the Colab prototype, a question outside the document ("What is the capital of France?") scored about 0.04 and was refused with "I don't know".
- In the Streamlit app with Gemini embeddings, the architecture question returned the correct chunk (frontend, backend, AI model/API, database) with a top score of 0.80. The next chunks scored 0.77 and 0.73.

## Lessons learned
- Chunk size affects retrieval. Smaller chunks gave more focused matches in my tests, but they can split an idea across two chunks. Larger chunks mix topics and weaken the match.
- Similarity scores depend on the embedding model. A threshold that worked with one model (0.15 in Colab) is far too low for another (scores of 0.73 to 0.80 in the app), so the threshold must be tuned on real questions for each model.
- A refusal depends on both the score threshold and the prompt, which tells the model to say "I don't know" if the context lacks the answer.

## Run locally
pip install -r requirements.txt
Create a .env file with: GEMINI_API_KEY=your_key
python -m streamlit run app.py

## Limitations and next steps
- Vectors live in memory and are lost when the app restarts. Next step: a vector database such as Chroma or FAISS.
- Text is split by character count, so sentences can be cut. Next step: split by sentences or headings.
- Scanned PDFs (images) are not supported, because they have no extractable text.
- The free API tier has daily limits, so heavy testing can hit a quota error.
- The minimum match score needs more testing with irrelevant questions in the Streamlit app.

## Author
Kanishka Sri D