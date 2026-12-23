# Deep Search context PDFs

Deep Search currently gathers evidence from the web only. Researchers often already hold key papers (paywalled articles, preprints, internal notes) that the web retrievers cannot reach. This feature lets the user attach PDFs to a Deep Search run so the report uses them alongside web sources.

## User story

### US1 — Attach PDFs to a Deep Search run
As a researcher, I want to attach my own PDFs to a Deep Search so that the report is grounded in papers I already have, not only in what the web retrievers find.

- Given a case and one or more uploaded PDFs, when I start research with an approved plan, then gpt-researcher runs in `hybrid` mode and the uploaded files are listed among the report sources.
- Given no uploaded PDF, when I start research, then Deep Search behaves exactly as today (`web` mode).
- Uploaded PDFs are saved in the case `bib_pdf/`, so they appear in the Staging Room and can be indexed for RAG chat.
- A file whose content is not a PDF (missing `%PDF` header) is rejected with a warning and is not saved.
- An uploaded filename is sanitized: it cannot write outside `bib_pdf/` (e.g. `../x.pdf`).
- If no text can be extracted from any attached PDF (scanned images), the run fails with an explicit message instead of a raw engine error.

## Design

All changes stay in `app.py`; the vendored engine is not modified.

- **UI** — a `st.file_uploader` (PDF only, multiple files) under the Deep Search query.
- **Storage** — a helper `save_context_pdfs(uploads, target_dir)` validates the header, sanitizes the name with the existing `safe_slug`, writes into `bib_pdf/` and returns the saved paths.
- **Engine** — `create_researcher(..., context_pdfs=...)` passes `report_source="hybrid"` and sets `researcher.cfg.doc_path` to the list of saved paths. gpt-researcher's `DocumentLoader` already accepts a list of files, so only the attached PDFs are read, not every file in `bib_pdf/` (older downloads, Markdown reports).

```mermaid
sequenceDiagram
    actor U as User
    participant App as app.py (Streamlit)
    participant FS as cases/<slug>/bib_pdf
    participant GR as GPTResearcher (hybrid)
    U->>App: upload PDFs + Start Research
    App->>FS: save_context_pdfs (validated, sanitized)
    App->>GR: report_source=hybrid, cfg.doc_path=[saved PDFs]
    GR->>GR: load PDFs (PyMuPDF) + web search
    alt text extracted
        GR-->>App: report (local + web sources)
    else no text in any PDF
        GR-->>App: ValueError
        App-->>U: explicit "no extractable text" error
    end
```

## Out of scope

- Using attached PDFs during research-plan generation (the plan stays web-based).
- OCR of scanned PDFs (MinerU indexing already handles them on the RAG side).
- Other formats (DOCX, TXT…), although the engine supports them.
- Removing uploaded PDFs from the case (existing file management applies).

## Assumptions

- Attached PDFs are stored in `bib_pdf/` rather than a separate folder, so one upload serves both Deep Search and later RAG indexing. A same-named file is overwritten.
- Streamlit's default upload limit (200 MB per file) is kept.
