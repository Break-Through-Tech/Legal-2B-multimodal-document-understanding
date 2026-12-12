# Legal 2B - Multimodal Document Intake - Break Through Tech AI Studio

Fall 2026 AI Studio project for legal operations teams, advised by Grace Lang and coached by Parth Dali.

## Project overview

When a scanned lease, patent, or petition comes in, someone has to figure out what it is, send it to the right person, and enter the details. We built a tool to help with that first pass. It recognizes five types of legal documents, sends unfamiliar pages to a reviewer, and pulls fields from accepted pages into JSON.

We also wanted to see which features work better for sorting documents: looking at the page image directly or using text from optical character recognition (OCR).

## Team members

| Name           | GitHub                                               | Contributions                                                                                         |
| -------------- | ---------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| Chinmaya Saran | [@ChinmayaSaran](https://github.com/ChinmayaSaran)   | Dataset-loading notebook, vision embedding loaders, and initial image-embedding experiments           |
| Diana Lucero   | [@httpsdluc](https://github.com/httpsdluc)           | Label exploration, scope policy, splits, Tesseract OCR pipeline, and vision-versus-text comparison    |
| James J. Wang  | [@4567jw](https://github.com/4567jw)                 | OCR text embedding experiments and evaluation in the comparison notebook                              |
| Santosh Pant   | [@thesantoshpant](https://github.com/thesantoshpant) | Class-level JSON schemas, legal-type classifier, out-of-scope detection, and Qwen extraction pipeline |

## Project highlights

- Compared eight ways to represent a page. SigLIP with k-means did best at grouping the 18 common formats, with an adjusted Rand index of 0.998.
- Sorted all 39 legal test pages correctly and sent 173 of 175 out-of-scope pages to review.
- Ran Qwen locally to extract fields. All 41 test replies parsed as JSON, and 37 of the 39 legal replies matched the expected schema.

## Setup and installation

Run commands from the repository root with Python 3.12 or newer. You can browse the saved results or run the tests without downloading model weights. To reproduce the experiments, you’ll need internet access for the dataset and weights.

### 1. Install dependencies and run the tests

```bash
git clone https://github.com/Break-Through-Tech/Legal-2B-multimodal-document-understanding.git
cd Legal-2B-multimodal-document-understanding
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`. For the OCR comparison, install Tesseract with `brew install tesseract` on macOS or `sudo apt-get install tesseract-ocr` on Ubuntu. If it is outside your PATH, set `TESSERACT_CMD` to the executable's path.

### 2. Load the data and reproduce the comparisons

```bash
python data/load_data.py --summary
python -m features.vision_embeddings
python -m features.ocr
python -m features.text_embeddings
python -m analysis.ocr_quality
python -m analysis.clustering
python -m analysis.legal_classifier
python -m analysis.detection
```

The dataset downloads to `data/raw/`. Look in `cache/` for OCR text and embeddings and in `results/` for the tables and plots. The train, validation, and test assignments are already checked in. To rebuild them, run `python data/scope.py`, `python data/splits.py`, then `python data/build_dataset.py` after loading the data.

### 3. Reproduce routing and extraction

```bash
python schemas/build_class_schemas.py
python -m extraction.route
python -m extraction.run_vlm --split val --limit 5
python -m extraction.run_vlm --split test
```

Routing uses the cached ColQwen2 features from step 2. Skip the schema build and routing commands to use the committed schemas and routing table. Generating fresh replies requires a CUDA enabled GPU.

Before generating fresh replies, move the corresponding split's `qwen3-vl-4b-instruct_<split>.jsonl` and `qwen3-vl-4b-instruct_<split>_run.json` out of `results/extraction/` to preserve the saved results. The runner skips IDs already in its output file and resumes when you run the same command again. See the [extraction guide](extraction/README.md) for output details.

## Data exploration

The OmniAI OCR Benchmark contains 1,000 business document images (about 360 MB) in a single upstream split. Each record includes an ID, page image, document type and quality metadata, a document-specific JSON schema, a reference JSON extraction, and a reference Markdown transcription. [OmniAI OCR Benchmark](https://huggingface.co/datasets/getomni-ai/ocr-benchmark)

We parsed the metadata, trimmed and uppercased type labels, and decoded the JSON-encoded reference transcriptions. Removing a trailing space from `SCANNED_TABLE` reduced the number of distinct formats from 37 to 36. The image encoders convert pages to RGB and cap their long edge at 1,536 pixels. Tesseract uses grayscale, rescales unusually small or large pages, and corrects orientation when its confidence is high enough. Font and quality metadata were used for analysis.

![Ranked format counts with the 30-page cutoff marked](results/figures/eda-format-frequency.png)

**Figure 1.** The 18 common formats contain 925 pages. Four rare formats have only one page each, so the 75 rare pages were reserved for testing how the detector handles unfamiliar types.

![Photo share by group, showing that all rare-format pages are photos](results/figures/eda-photo-share.png)

**Figure 2.** All 75 rare-format pages are tagged as photos, compared with 4 of 264 core legal pages. A detector could pick up on the fact that a page is a photo and use that as a shortcut.

The classifier covers real estate documents, commercial leases, patents, petition forms, and proxy voting documents. Account statements, credit card statements, and Form 1040 are included among the out-of-scope examples. The common formats were split approximately 70/15/15 by format with seed 42.

| Scope                   | Train | Validation | Test | Total |
| ----------------------- | ----: | ---------: | ---: | ----: |
| Five core legal formats |   184 |         41 |   39 |   264 |
| Other common formats    |   463 |         98 |  100 |   661 |
| Rare formats            |     0 |          0 |   75 |    75 |

The presentation also describes an exploratory eight-type experiment with a 70/30 split. The main pipeline and the results below use the five-type scope and three-way split. [Exploratory notebook](Legal2B_Group_Notebook_embedding%2BOCR.ipynb) · [Scope policy](docs/scope_policy.md) · [Split documentation](docs/splits.md)

## Model development

1. **Compare page representations.** We started with a 32 × 32 grayscale thumbnail to see how far layout alone could take us. We then compared ColQwen2, SigLIP, and DINOv2 with Tesseract text encoded using TF-IDF/SVD or BGE. Running the same text encoders on the reference transcriptions helped us see how much OCR errors mattered. We used the pretrained encoders as-is and fit TF-IDF/SVD on the training split. We compared six clustering methods against random assignments using adjusted Rand index (ARI) and normalized mutual information (NMI).
2. **Classify and route.** We used the same logistic regression setup across feature sets: standardize the features, train on 184 legal pages, and tune for macro F1 on validation. We chose ColQwen2 for routing because it separated the formats well and handled the legal photos better than the other image encoders in our small check. A page goes to `REVIEW` if the classifier is unsure or if the page is too different from its five nearest legal training examples by cosine similarity. We set both thresholds on validation.
3. **Extract fields.** We merged the schemas from each type's training pages into one schema per type. Qwen3-VL-4B-Instruct runs locally and gets the page image and the schema for the predicted type. We ask it for a JSON object with `null` for missing fields. We used greedy decoding and did no fine-tuning.

## Code highlights

| Location                                                     | What it does                                                                                                                                                |
| ------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`data/`](data/)                                             | Loads the benchmark, applies scope rules, and builds the split and document manifests. Join tables by document ID.                                          |
| [`notebooks/`](notebooks/)                                   | Holds the dataset-loading and label exploration notebooks.                                                                                                  |
| [`features/`](features/)                                     | Runs Tesseract and caches image, OCR text, and reference text embeddings.                                                                                   |
| [`analysis/`](analysis/)                                     | Compares OCR quality, clustering, classification, and out-of-scope detection. `fit_detectors()` fits the confidence and distance checks used by the router. |
| [`schemas/`](schemas/)                                       | Merges training-document schemas into class schemas and reports validation coverage.                                                                        |
| [`extraction/`](extraction/)                                 | `route_documents()` assigns a type or sends a page to review. `run_vlm.py` prompts Qwen and saves parsed replies as JSON Lines.                             |
| [`results/`](results/), [`docs/`](docs/), [`tests/`](tests/) | Hold saved metrics and figures, experiment notes, and tests for splitting, schema merging, detection, and extraction.                                       |

## Results and key findings

| Task                                            | Metric                             | Result                                                                                                                            |
| ----------------------------------------------- | ---------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| Clustering, 925 pages across 18 common formats  | K-means ARI (higher is better)     | Pixel baseline **0.104**, OCR + BGE **0.905**, ColQwen2 **0.929**, SigLIP **0.998**                                               |
| Five-type classification, 39 legal test pages   | Test accuracy / macro F1           | Majority baseline **23.1% / 0.075**, ColQwen2 **100% / 1.000**                                                                    |
| Out-of-scope detection, 175 negative test pages | Pages flagged for review           | ColQwen2 confidence only **172/175**, distance only **169/175**, either check **173/175**. All three accepted all 39 legal pages. |
| Schema-guided extraction, test split            | JSON parsing and schema validation | **41/41** replies parsed as JSON at generation time, and **37/39** legal replies passed their class schema.                       |

Every feature set got all 39 legal test pages right, including the thumbnail baseline. The differences were clearer when we clustered all 18 common formats. SigLIP with k-means matched the known groups most closely by ARI, and ColQwen2 had the highest silhouette score for those groups (0.624). We also checked the four legal photos from training. The distance detector flagged none with ColQwen2, two with SigLIP, and all four with DINOv2.

[Embedding comparison](docs/embedding_comparison.md) · [Classifier metrics](results/classifier_comparison.csv) · [Detector metrics](results/detection_comparison.csv) · [Extraction evaluation](extraction/README.md)

## Discussion and reflection

- **The classification test was small and the templates were consistent.** Even the thumbnail baseline got all 39 legal test pages right. We still need to see how the classifier does on layouts it has never seen.
- **Rotated pages were harder for OCR.** Average word recall dropped from 78.6% on upright pages to 49.1% on rotated pages. All four legal photos and all eight rotated legal pages ended up in training, so we could only assess those cases outside the end-to-end test.
- **We chose the combined review rule after looking at the test results.** Both checks already caught every out-of-scope page in validation, so there was no clear winner there. The combined rule's recall needs to be checked on a fresh set.
- **We checked the shape of the JSON and still need to check its values.** A malformed lease date and a proxy voting field at the wrong nesting level caused the two legal schema failures on test. The fields also vary from page to page in patents and proxy voting documents, which matters when comparing replies with reference JSON.

## Next steps

- Score field-level extraction against reference JSON, including wrong routes and documents sent to review. Report schema validity alongside field accuracy.
- Build a fresh test set with unseen templates, rotated scans, and phone photos. Choose the routing rule on validation before scoring it.
- Test whether adding the three legal-adjacent formats improves routing, and evaluate shorter or stricter schemas for long proxy voting tables.

## License

The repository has no declared software license. The dataset is available under the MIT License. [OmniAI OCR Benchmark](https://huggingface.co/datasets/getomni-ai/ocr-benchmark)
