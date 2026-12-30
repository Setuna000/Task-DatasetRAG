# Task-DatasetRAG

**Task-DatasetRAG** is a materials-science scientific dataset discovery system covering the full offline-to-online pipeline:

- **Offline**: PDF preprocessing → structured dataset/lineage extraction → seed-initialized incremental entity resolution → hierarchical canonical knowledge base (`kb/train449` prebuilt and included).
- **Online (G5 Final)**: closed-book draft → local precedent-paper evidence retrieval & audit → conservative evidence-guided refinement → Top-10 dataset recommendations.

The online engine is the simplified **G5 Final** configuration: it does **not** use online Tier-1/2/3 denoising or lineage rollup; all 849 active KB entities are eligible directly, while keeping draft–audit–conservative refinement and precedent-paper co-usage evidence.

---

## 1. Repository structure

```text
Task-DatasetRAG/
├── pyproject.toml / requirements.txt     # installable Python package
├── .env.example                           # API configuration template (never commit .env)
├── seeds/
│   ├── seed_datasets.json                 # 27 materials-science seed databases
│   └── seed_datasets.csv
├── kb/
│   └── train449/                          # prebuilt KB from 449 training papers
│       ├── datasets.json                  # 850 entities (849 active)
│       ├── dataset_relations.json         # offline lineage edges (produced offline)
│       ├── dataset_mentions.json          # 1,299 paper–dataset mentions
│       ├── ds_vecs.npy / task_vecs.npy    # dual-layer embeddings
│       ├── faiss_*.index                  # FAISS indexes
│       └── graph_viewer.html              # standalone interactive KG viewer
├── src/task_dataset_rag/
│   ├── offline/
│   │   ├── preprocess.py                  # PDF extraction, NFKC fix, reference trimming
│   │   ├── extractor.py                   # single-turn structured mention extraction
│   │   ├── registry.py                    # seed-initialized 3-tier entity resolution
│   │   └── pipeline.py                    # offline extract_corpus pipeline
│   ├── kb/
│   │   ├── builder.py                     # cleanup, embeddings, hierarchical KG build
│   │   └── viewer.py                      # HTML5 Canvas KG viewer exporter
│   ├── online/
│   │   ├── retrieval.py                   # G5 evidence retrieval + draft audit
│   │   └── engine.py                      # TaskDatasetRAGEngine (Draft–Verify–Augment)
│   ├── config.py / cli.py
├── examples/quickstart.py
└── docs/
    ├── evidence_card.html                 # evidence-card field diagram
    └── ablation_report_g5.md              # G5 ablation summary (aggregate metrics)
```

PDFs, local caches, API keys, and evaluation gold data are intentionally **not** committed.

---

## 2. Installation

Python ≥ 3.10. Recommended using a conda environment:

```bash
conda create -n task_dataset_rag python=3.11 -y
conda activate task_dataset_rag
pip install -e .
```

Or install dependencies directly:

```bash
pip install -r requirements.txt
```

Configure API credentials:

```bash
cp .env.example .env
# edit .env with your QWEN_API_KEY / QWEN_BASE_URL / QWEN_MODEL / QWEN_EMBEDDING_MODEL
```

The project works with any OpenAI-compatible endpoint (default: Alibaba Cloud DashScope + Qwen).

---

## 3. Quick start (online, using the included KB)

### CLI single query

```bash
task-dataset-rag query --kb-dir kb/train449 \
  "Training a universal machine-learning interatomic potential for solid-state electrolytes with DFT relaxation trajectories and formation energy benchmarks."
```

### CLI batch mode

Input JSON: `[{"id": "q1", "query": "..."}, ...]`

```bash
task-dataset-rag query --kb-dir kb/train449 \
  --batch-file queries.json --out-dir outputs/batch_run --workers 6
```

Outputs: `answers.json`, `trace.jsonl`, `run_summary.json`.

### Python API

```python
from pathlib import Path
from task_dataset_rag import TaskDatasetRAGConfig, TaskDatasetRAGEngine

config = TaskDatasetRAGConfig.from_env(Path(".env"))
engine = TaskDatasetRAGEngine(kb_dir=Path("kb/train449"), config=config)

result = engine.recommend(
    "Inverse design of MOFs for CO2 capture with adsorption and DFT descriptors."
)
print(engine.kb.stats)
print(result["datasets"])
```

Or run the example: `python examples/quickstart.py` (requires `.env` in repo root).

### Visualize the KB

```bash
task-dataset-rag visualize --kb-dir kb/train449 --out-html kb/train449/graph_viewer.html
```

---

## 4. Offline pipeline (from your own PDF folder)

```bash
# Step 1-2: extract datasets, mentions, roles and lineage from PDFs
task-dataset-rag extract \
  --pdf-dir path/to/pdfs \
  --seed-file seeds/seed_datasets.json \
  --out-dir outputs/extract \
  --workers 8

# Step 3: clean, embed and build the hierarchical KB (with viewer)
task-dataset-rag build-kb \
  --extract-dir outputs/extract \
  --kb-dir outputs/my_kb \
  --with-viewer
```

Offline stages:

1. **Preprocess**: PyMuPDF text extraction, NFKC ligature repair, smart reference trimming while retaining Data/Code Availability and Methods sections.
2. **Structured extraction**: dataset mentions with granularity tags (`base / version / snapshot / subset / derived`), usage roles (`train_eval / pretrain / benchmark_test / structure_source / new_curated`), name-leak-free task descriptions, keywords, and evidence quotes.
3. **Entity resolution & lineage**: deterministic seed-based guardrails → dual-view vector + clue recall → five-class LLM adjudication; records typed lineage edges (`SUBSET_OF / VERSION_OF / SNAPSHOT_OF / DERIVED_FROM`).
4. **KB build**: canonical tables, dataset/task embeddings, FAISS indexes, and interactive graph viewer.

---

## 5. Online G5 Final pipeline

1. **Step 1 — Closed-book draft**: `qwen-plus (temperature=0.0)` recommends an initial Top-10 without corpus hints.
2. **Step 2 — Local precedent evidence + audit (0 LLM)**:
   - Paper-level hybrid retrieval (BM25 + max task-vector similarity RRF) over 416 training papers → Top-15 precedent papers;
   - Local consensus voting `w_p = (1/log2(rk+1)) * max(0.1, pd_score)` over all active entities;
   - Entity-level BM25 + dense RRF tie-breaker;
   - Top-10 evidence cards from all 849 active entities;
   - Deterministic `Grounder` draft audit: `VERIFIED` / `UNVERIFIED`, canonical title, granularity, `corpus_papers`, direct precedent count;
   - Top-5 precedent-paper dataset bundles.
3. **Step 3 — Conservative refinement (1 LLM call)**: evidence-guided edit preserving verified backbone and replacing unverified/generic portals, returning 10 ranked dataset names.

No online Tier-1/2/3 filtering and no lineage rollup are applied in G5 Final; offline lineage edges remain available in the KB but are not used online.

---

## 6. Evaluation summary (100-query materials benchmark, k=10, 3-run average)

Metrics on the stratified evaluation kit (Overall, n=100; mean over 3 independent runs):

| System | L1-mAP@10 | L2-mAP@10 | nDCG@10 | L2-R@10 |
| :--- | :---: | :---: | :---: | :---: |
| Pure LLM (qwen-plus closed-book) | 0.5292 | 0.4396 | 0.5324 | 0.5760 |
| Naive RAG (k=15) | 0.4513 | 0.3739 | 0.4546 | 0.5741 |
| KATS (Searcher) | 0.3618 | 0.2803 | 0.3626 | 0.4745 |
| RARR (local train449 corpus) | 0.3623 | 0.2668 | 0.3607 | 0.4668 |
| MaterialsRAG (DVA v2) | 0.5761 | 0.4801 | 0.5696 | 0.6861 |
| **Task-DatasetRAG (G5 Final)** | **0.5850** | **0.4948** | **0.5773** | **0.6892** |

Ablations show Draft Backbone is the strongest tested component; Conservative Audit gives modest head/overall gains; Precedent-Paper Co-usage improves head-only substantially but shows no overall significance and a negative point estimate on tail-only. Evidence-card field layout: [docs/evidence_card.html](docs/evidence_card.html).

---

## 7. Data & privacy notes

- The included `kb/train449/` contains canonical dataset/entity tables and embeddings derived from 449 training papers; raw PDFs are not included.
- `.env` files, API keys, caches, local outputs, and evaluation gold data are excluded by `.gitignore` and should never be committed.
- To rebuild a KB from your own PDF collection, use the offline commands above; no raw PDFs are required for online inference when using the included KB.

## License

MIT (see [LICENSE](LICENSE)).
