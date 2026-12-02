# rag-data-prep-pipeline

Governed data preparation for retrieval-augmented generation (RAG): PII redaction, heading-aware chunking,
incremental re-indexing, role-based retrieval filtering, and an automated retrieval-quality gate in CI.

> **Portfolio project.** Independently written, clean-room demonstration. The three policy documents in
> `data/docs/` are **fictional** and were written for this repository; the "PII" in them (900-series SSN,
> 555 phone number, example.com email) is fake test data for the redaction step.

## Business problem

An LLM assistant is only as trustworthy as the data it retrieves. Common failures are: sensitive identifiers leaking
into the vector store, chunks that lose their context ("decided within 30 days" — decided what?), users retrieving
documents they are not entitled to see, full re-embedding of every document on every change, and no measurement of
whether retrieval actually finds the right passage. This pipeline addresses each one as a data-engineering problem.

## Pipeline

```mermaid
flowchart LR
    D[Markdown docs<br/>+ front-matter:<br/>doc_id, title, access] --> P[Redact PII<br/>SSN, email, phone,<br/>member ID, name]
    P --> C[Chunk by ## heading<br/>window + overlap<br/>title > section prefix]
    C --> H[Content hash<br/>manifest diff]
    H --> E[Embed<br/>pluggable Embedder]
    E --> I[(Vector index<br/>embeddings.npy<br/>chunks.jsonl)]
    I --> S[Search<br/>role-filtered]
    I --> V[Evaluate<br/>recall@3, MRR<br/>CI gate]
```

## Tech stack

Python 3.11 · NumPy · scikit-learn (TF-IDF as a local embedding stand-in) · PyYAML · pytest · ruff · GitHub Actions

The `Embedder` protocol (`fit`, `encode`) lets you swap in a sentence-transformer model or a hosted embedding API,
and the index can be replaced by a managed vector store (for example Databricks Vector Search or pgvector) without
changing the redaction, chunking or evaluation code.

## Quick start

```bash
pip install -r requirements-dev.txt
export PYTHONPATH=src
python -m ragprep.cli build
python -m ragprep.cli search "how long to file an appeal" --role member_services
python -m ragprep.cli evaluate --min-recall 0.8
pytest -q
```

## Sample output

```
build    {"chunks": 11, "new_or_changed": 11, "removed": 0, "pii_redactions": 5}
evaluate {"questions": 10, "recall@3": 1.0, "mrr": 1.0, "misses": []}

search "how long to file an appeal" --role member_services
0.260  claims-process#appeals-0
       Claims Submission and Appeals Guide > Appeals: A member or provider may file an appeal within 60 days ...
0.069  claims-process#escalation-contact-0
       ... Escalation contact: Example escalation note: member [NAME] (member ID [MEMBER_ID], SSN [SSN], phone [PHONE] ...
```

The second result shows redaction working: the stored chunk only contains typed placeholders.

## Controls and how they are tested

| Control | Implementation | Test |
|---|---|---|
| No PII in the index | Regex redaction before chunk text is stored | `test_redact_masks_all_pii_types`, `test_no_pii_survives_into_any_chunk` |
| Context-preserving chunks | Split on headings, window with overlap, prefix `title > section` | `test_chunks_overlap_and_carry_section_context` |
| Entitlements | `access` tags from front-matter; search filters by role before ranking | `test_access_control_filters_results` |
| Incremental indexing | SHA-256 per chunk, manifest diff | `test_incremental_manifest_detects_changes` |
| Retrieval quality gate | Labeled questions, recall@3 and MRR; CI fails below 0.8 | `test_retrieval_quality_meets_threshold` |
| Input contract | Documents without `doc_id`/`title`/`access` are rejected | `test_missing_front_matter_is_rejected` |

## Limitations

- Regex redaction catches structured identifiers and a simple name pattern; production systems should add an NER-based detector (for example Microsoft Presidio) and human review of samples.
- The evaluation set has 10 questions over 3 short documents, so the perfect score shows that the gate works, not that retrieval is solved. Grow the set with real user questions.
- TF-IDF is lexical; semantic embeddings will handle paraphrases better.

## Next steps

Semantic embedder option, hybrid (BM25 + vector) ranking, chunk-level lineage to source document versions, and an
LLM-as-judge answer evaluation stage.

## License

MIT
