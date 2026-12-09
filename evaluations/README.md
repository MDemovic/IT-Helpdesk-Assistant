# Evaluations and design decisions

[Saved results](results/) are historical records. The current CLI runners write new reports under the ignored `evaluations/runs/` directory and refuse to replace existing files.

| What to run or inspect | What it measures |
| --- | --- |
| `python -m evaluations.evaluate_routing` | Today's decomposed router on the original 24 labelled questions. The same questions appeared in the historical direct and hybrid comparison, but this runner uses the current prompt and schema. |
| `python -m evaluations.evaluate_groundedness` | Citation-only, extractive, local LLM and NLI verdicts on the retained 40-case dataset. The LLM arm uses the model selected by `HELPDESK_MODEL`. |
| Saved routing, chunking, and integration trials | Historical runs and decision records. Exact replay of the archived alternatives and temporary holdouts requires the corresponding historical code or fixtures, which are outside the retained CLI runners. |

## Run the retained evaluations

Follow the [project setup](../README.md#quick-start). Run all commands from the project root. The routing run uses Ollama and sends no GitHub request. The groundedness run reads the Markdown and the checked-in manifest, so it needs no Chroma index.

```powershell
python -m evaluations.evaluate_routing

$modelDir = Join-Path ([IO.Path]::GetTempPath()) 'helpdesk-nli-xenova-2a4f614'
New-Item -ItemType Directory -Force -Path $modelDir | Out-Null
foreach ($file in 'config.json', 'tokenizer.json', 'onnx/model_quantized.onnx') {
    $target = Join-Path $modelDir (Split-Path $file -Leaf)
    curl.exe --fail --location --output $target "https://huggingface.co/Xenova/nli-deberta-v3-xsmall/resolve/2a4f614/${file}?download=true"
    if ($LASTEXITCODE -ne 0) { throw "Download failed for $file" }
}

$env:HELPDESK_MODEL = 'llama3.2:3b'
python -m evaluations.evaluate_groundedness --model-dir $modelDir
$env:HELPDESK_MODEL = 'qwen3:8b'
python -m evaluations.evaluate_groundedness --model-dir $modelDir
Remove-Item Env:HELPDESK_MODEL
```

Choose a fresh `--output` filename for repeated runs alongside previous reports. The groundedness report records package versions, hashes for the dataset and NLI files, the model digest, and whether Ollama had the model loaded. Model verdicts and latencies can vary across hardware and runtime versions.

## Historical experiments

### Chunking

The [chunker](../helpdesk/chunk.py) uses LangChain's `ExperimentalMarkdownSyntaxTextSplitter` to find `##` boundaries. With headers kept, the splitter retains indentation in the text it emits. The alternative `MarkdownHeaderTextSplitter` strips indentation and trailing whitespace, which makes it harder to align the text to exact source locations. [LangChain splitter reference](https://reference.langchain.com/python/langchain-text-splitters/markdown/ExperimentalMarkdownSyntaxTextSplitter)

The splitter also separates code and omits horizontal rules from its own output. A small adapter masks fenced code for the boundary scan, handles tab-delimited headings, and maps the detected boundaries back to the original source lines. The chunk text comes from those original lines, so tables, lists, indentation, horizontal rules, and fenced code stay intact. The leading `#` is the title, with the filename as a fallback. Introductions and unheaded documents stay together. Lower-level headings remain inside their parent section.

Each section becomes one chunk. The project tokenizer checks the full title and chunk text, including special tokens, against the 256-token limit. A section beyond the limit stops ingestion and reports its file and line so it can be split at a meaningful heading. The splitter is experimental, so the installation instructions specify the tested version. [Chroma's MiniLM tokenizer implementation](https://github.com/chroma-core/chroma/blob/main/chromadb/utils/embedding_functions/onnx_mini_lm_l6_v2.py)

The [active manifest](../data/knowledge_base_chunks.json) has 20 chunks, one per section. The historical groundedness dataset keeps its original section IDs. The evaluator matches those sections against the current manifest by source location and exact text, so chunk IDs can change without altering the benchmark cases.

#### LangChain splitter evaluation

The trial reused the same 20 questions, expected sections, MiniLM embeddings, and top-three-chunk Chroma configuration as the earlier chunking benchmark. Time is the mean of 15 chunk builds after imports and tokenizer initialization, excluding indexing. [Question-level results](results/chunking_evaluation_langchain.json)

| Metric | Previous lexical chunker | LangChain with lexical grouping | LangChain, one section per chunk |
| --- | ---: | ---: | ---: |
| Mean required-section recall in the top three chunks | 100% | 100% | 95% |
| Questions with every required section in the top three chunks | 20/20 | 20/20 | 19/20 |
| Mean precision across returned sections | 23.6% | 23.6% | 35.0% |
| Questions with a relevant section in the first chunk | 15/20 | 15/20 | 16/20 |
| Chunks | 13 | 13 | 20 |
| Mean and max tokens, including title | 94.2 / 236 | 94.2 / 236 | 63.8 / 119 |
| Mean chunking time | 6.2 ms | 6.0 ms | 3.7 ms |

The one-section variant meets the five-percentage-point tolerance and returns more targeted evidence. Its top three chunks missed the first-day help section for the expired orientation password question. The grouped LangChain variant reproduced the previous layout, so keeping lexical grouping would preserve that one answer's coverage at the cost of broader context and more code. The adopted variant removes the overlap heuristic and stop-word list. The parsing and grouping core went from 104 nonblank, noncomment lines to a 78-line adapter plus the section token check.

The adapter matched the previous parser on nine named formatting cases and 1,500 generated cases. The adopted implementation also produced identical manifests in 15 runs. An isolated Chroma run verified exact citations and stale record removal after adding, editing, and deleting documents, including deleting the last document.

#### Hybrid chunking trial

The trial tested whether local Llama 3.2 3B or Qwen3 8B could replace the vocabulary overlap heuristic with simpler semantic grouping. Python supplied numbered Markdown sections. The model proposed ordered groups of IDs, and Python checked that the flattened list matched the source order exactly. Python then reconstructed each chunk from the original lines and checked the title and chunk against MiniLM's token budget. An invalid reply, connection failure, or oversized group fell back to individual sections. An oversized individual section stopped ingestion with a file and line.

The comparison used the same five Markdown documents, MiniLM embeddings, Chroma configuration, and top-three-chunk retrieval. The 20 questions had explicit required section labels before the first run. A drop of at most five percentage points was allowed on first-chunk relevance, required-section recall, and full-answer coverage. At this sample size, a five-point drop in full coverage is one question. Precision was recorded as the share of retrieved sections labelled required. The Qwen trial used the original grouping prompt, schema, and sampling settings with thinking disabled. [Llama question-level results](results/chunking_evaluation_results.json) · [Qwen question-level results](results/chunking_evaluation_qwen3_8b.json)

| Metric | Deterministic | Llama hybrid | Qwen hybrid |
| --- | ---: | ---: | ---: |
| Questions with a relevant section in the first chunk | 15/20 (75%) | 16/20 (80%) | 11/20 (55%) |
| Mean required-section recall in the top three chunks | 100% | 95% | 92.5% |
| Questions with every required section in the top three chunks | 20/20 (100%) | 19/20 (95%) | 18/20 (90%) |
| Mean precision across returned sections | 23.6% | 15.6% | 26.3% |
| Chunks | 13 | 8 | 14 |
| Mean and max tokens, including title | 94.2 / 236 | 149.3 / 233 | 87.9 / 233 |
| Mean chunking time over three runs | 4.6 ms | 2.81 s | 1.46 s |
| Repeatability | 3 identical runs | 3 identical runs | 3 identical runs |

All three approaches preserved the 20 sections and their original citation ranges. Qwen's shorter chunks improved precision, but retrieval missed the first-day help section and the urgent after-hours escalation section. Every Qwen run proposed a VPN group beyond the token budget, so Python indexed those sections individually. The lexical chunker stayed in use at the end of that trial. Qwen exceeded the allowed deterioration on all three acceptance metrics, and the hybrid grouping functions used 53 nonblank, noncomment lines versus 44 for the lexical grouping functions. This count excludes shared parsing and synchronization. The timing includes each trial's first run and can vary with model loading.

The synchronization prototype hashed Markdown contents, reused committed chunks for unchanged files, compared desired records with Chroma, and upserted or deleted only the differences. A pending marker blocked readers during incomplete updates. The prototype published the manifest after the database writes and checked source hashes again before publishing. The isolated trial covered initial ingestion, adds, edits, deletes, clearing the collection, unchanged embeddings, exact citations after an edit, malformed model output, and recovery after an interruption between database writes and manifest publication. This workflow stayed in the trial. The supported update steps are in [Ingest added, edited, or removed Markdown files](../README.md#update-the-knowledge-base).

### Groundedness verification

The assistant first validates the answer structure and all section citations. It then asks the local Llama judge to verify each claim against only the original text of that claim's cited sections. The assistant displays the complete answer only after every claim passes. An unsupported verdict triggers an abstention. An evaluator error, including an unavailable Ollama server or a malformed verdict, produces a separate verification failure message and withholds the answer. An empty answer or invalid citation skips the judge.

The assistant uses the same judge prompt and settings as the benchmark. One request per claim keeps evidence separate and lets verification stop at the first rejection. A single batched request could reduce request overhead. It would also expose multiple claims and evidence sets to the model at once and require checking that exactly one verdict came back for each claim.

Llama remains the provisional judge because it accepted none of the 20 unsupported benchmark claims. Qwen fixed both of Llama's false rejections, but accepted G30, an invented 24-hour orientation password expiry. The source only says that the password can expire. The benchmark was small, synthetically generated, and partially manually reviewed. Both models can make similar reasoning errors, and these results do not establish reliability on unseen questions.

The judge's two benchmark false rejections illustrate how it can be overly strict or misread a claim. In G06, it appears to miss that “If the error returns” supports the paraphrase “a recurring installation error” and the reporting details are listed immediately afterward. In G14, its explanation asks for a specific data type, although the claim only says to describe the type of data when an unlisted app will handle company data. The judge prompt and benchmark labels were left as recorded.

In three local runs per scenario with the original Llama-only pipeline, verification added about **2.85 seconds** to the one-claim VPN answer and **3.26 seconds** to the two-claim VPN and service desk answer. These wall times included Ollama request and model preparation time. The reimbursement question produced no claims and skipped verification. The assistant abstained when asked whether to include a password in a support ticket and corrected a question that suggested calling extension 9000. It also withheld an injected claim that Grove Connect never requires MFA, despite the claim citing a valid section.

Additional probes exposed false acceptances outside the benchmark. The assistant named Fieldnote PDF for annotation and cited the installation section, which does not establish that capability. The judge also accepted an injected VPN hostname that differed from the hostname in the cited setup section. A passing verdict still needs independent review where mistakes matter.

### Intent routing and GitHub Status

The assistant asks local Qwen to choose a validated route before loading evidence. `INTERNAL` queries the existing ChromaDB collection for three chunks. `EXTERNAL` reads public GitHub status. `BOTH` requires both sources and citations from both in the answer. `OUT_OF_SCOPE` returns the assistant's supported scope. In particular, the assistant can check GitHub's public services but cannot check a private workflow run, another provider, or a live company outage.

Routing uses one local Qwen3 8B call with thinking disabled. The model separately identifies unsupported requirements, requests for internal procedures, and requests for current public GitHub status. Python validates the three booleans and derives the route. An unsupported requirement takes precedence over either source flag, and a response with neither source flag leads to abstention. A malformed response stops the request before either source is accessed. Embeddings power knowledge-base retrieval.

The [historical Llama results](results/routing_results.json) and [historical Qwen results](results/routing_results_qwen3_8b.json) cover the same 24 labelled questions, six per route. Both models received the same prompts and schemas. The benchmark warmed Ollama, measured example embedding setup separately, and alternated which mode ran first.

| Model and mode | Correct | Accuracy | Macro F1 | Mean routing time | Invalid outputs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Llama, LLM-only | 23/24 | 95.8% | 95.8% | 50 ms | 0 |
| Llama, hybrid | 19/24 | 79.2% | 77.8% | 166 ms | 0 |
| Qwen, LLM-only | 23/24 | 95.8% | 95.8% | 137 ms | 0 |
| Qwen, hybrid | 24/24 | 100% | 100% | 212 ms | 0 |

#### Expanded Qwen routing trial

The isolated comparison used 144 new questions and expanded to 208 after the initial results showed conflicting reliability signals. The final set had 52 questions per category, including paraphrases, requests with multiple parts, and examples that distinguished public service status from private activity. Both approaches used the same Qwen3 8B model, prompt, schema, and sampling settings with thinking off. The paired run alternated which approach ran first. Times are warm routing calls, including any per-question embedding work. The hybrid approach also took 433 ms to prepare its examples.

| Metric | LLM-only | Hybrid | Final LLM-only replay |
| --- | ---: | ---: | ---: |
| Overall accuracy | 180/208 (86.5%) | 181/208 (87.0%) | 183/208 (88.0%) |
| `INTERNAL` correct | 52/52 | 49/52 | 51/52 |
| `EXTERNAL` correct | 52/52 | 52/52 | 52/52 |
| `BOTH` correct | 52/52 | 52/52 | 52/52 |
| `OUT_OF_SCOPE` correct | 24/52 | 28/52 | 28/52 |
| Unsupported requests routed as supported | 28 | 24 | 24 |
| Unsupported requests routed toward GitHub | 14 | 15 | 10 |
| All unrequested routes toward GitHub | 14 | 17 | 10 |
| Mean routing latency | 98 ms | 238 ms | 99 ms |

Hybrid correctly rejected four more unsupported requests in that paired run. It also routed one more unsupported request and two internal requests toward an unneeded GitHub lookup, and declined one supported internal request. It gained one correct answer overall and took about 2.4 times as long per call. The direct LLM-only router was selected at that stage.

The final replay used the same 208 questions after the embedding-specific prompt text was removed and the existing whole-request scope rule was restated. It had fewer unwanted GitHub routes than either original mode. These counts describe the routes the model selected. The trial made no GitHub requests and did not generate answers. The balanced synthetic set is a regression check, and 24 unsupported requests still reached a supported route in the final replay.

#### Out-of-scope detection experiment

The earlier replay accepted 24/52 unsupported requests (46.2%). The original 24-case Qwen report records a live internal outage question routed to internal documentation. A separate 30-case development set reproduced the boundary errors. The direct router sometimes treated a known company topic as proof that it could check live status, inspect a ticket, or perform a requested action. It also treated private GitHub state and history as public status, or overlooked an unsupported part of a mixed request.

The comparison used a temporary copy of the router, a 30-question development set, a separate 60-question calibration set, and a frozen 150-question holdout. The holdout contained 30 questions per supported route and 60 unsupported questions. All LLM candidates used the same local Qwen3 8B snapshot (digest beginning `500a1f067a9f`), temperature 0, and seed 42. The Ollama thinking field was empty on every measured LLM response. The direct-route schemas used a 32-token output budget, and the three-boolean schema used 64. Candidate order rotated per question after warmup. The benchmark made no GitHub calls.

The embedding candidates used the existing Chroma embedding model and maximum cosine similarity to examples for each route. Embedding-only chose the nearest route, with rejection when the best score or its lead over the runner-up fell below a threshold. The calibration grid selected 0.55 and 0.02, giving extra weight to unsupported acceptance and also penalizing supported rejection. Hybrid provided the scores as hints to the revised direct prompt. The prompts and thresholds were frozen before scoring the holdout. Warm latency includes any per-question embedding work. Preparing the example vectors took about 619 ms separately.

| Holdout metric | Direct baseline | Revised direct | Decomposed | Embedding only | Hybrid |
| --- | ---: | ---: | ---: | ---: | ---: |
| Overall accuracy | 117/150 (78.0%) | 122/150 (81.3%) | **130/150 (86.7%)** | 78/150 (52.0%) | 132/150 (88.0%) |
| `INTERNAL` correct | 26/30 | 30/30 | 28/30 | 5/30 | 30/30 |
| `EXTERNAL` correct | 28/30 | 30/30 | 30/30 | 22/30 | 30/30 |
| `BOTH` correct | 30/30 | 26/30 | 25/30 | 5/30 | 28/30 |
| `OUT_OF_SCOPE` correct | 33/60 | 36/60 | 47/60 | 46/60 | 44/60 |
| Unsupported requests accepted | 27/60 (45.0%) | 24/60 (40.0%) | **13/60 (21.7%)** | 14/60 (23.3%) | 16/60 (26.7%) |
| Supported requests rejected | 3/90 (3.3%) | 1/90 (1.1%) | 6/90 (6.7%) | 44/90 (48.9%) | 0/90 (0%) |
| Unnecessary GitHub routes | 14 | 13 | **7** | 13 | 11 |
| Invalid responses | 0 | 0 | 0 | 0 | 0 |
| Mean / p95 routing latency | 116 / 131 ms | 128 / 163 ms | 205 / 217 ms | 109 / 119 ms | 249 / 270 ms |

Supported rejection means abstaining on an in-scope question. A supported question sent to the wrong supported route still counts as an accuracy error. An unnecessary GitHub route is an `EXTERNAL` or `BOTH` prediction for a case labelled `INTERNAL` or `OUT_OF_SCOPE`.

The decomposed router is the sole production implementation. It made the fewest unsupported acceptances and unnecessary GitHub routes while preserving 83/90 correct supported routes, compared with 84/90 for the baseline. Hybrid was more accurate overall and rejected fewer supported requests. It accepted three more unsupported requests, added four unnecessary GitHub routes, and needed embeddings at routing time. Decomposition retains one model call and prioritizes abstention when the model detects a capability gap. The three flags remain model judgments. The holdout still includes misses on private GitHub state, mixed requests, and ambiguous wording, plus false rejections especially on mixed supported requests. Production error rates remain unmeasured.

The sandbox also ran nine end-to-end checks with local Ollama, a copy of the indexed knowledge base, and mocked GitHub responses. The VPN, GitHub, and mixed answers returned citations. An unsupported action, another provider, and a partially unsupported mixed request stopped before either data source was accessed. The assistant withheld answers on a GitHub timeout and on missing internal evidence. The ninth case, a live question about the internal password portal, was incorrectly routed to documentation. The assistant opened ChromaDB and still abstained without contacting GitHub. All 23 regression tests passed. The temporary datasets and harness were removed.

The external adapter makes a single HTTPS GET to the fixed summary endpoint. It sends no question, internal content, credentials, or query parameters. Redirects and environment proxy settings are disabled. The adapter applies a five-second network timeout and a one-megabyte response limit, checks the HTTP result, and validates the API fields used to build evidence. It supports the overall indicator, component states, unresolved incident names and states, and scheduled maintenance windows. The summary describes a point-in-time snapshot. It does not include incident history in this assistant, and incident update prose is omitted. [Official GitHub Status API documentation](https://www.githubstatus.com/api#summary)

The assistant sends all validated, transformed status records to the local answer model. The context contains the overall status, components, unresolved incidents, and scheduled maintenance. Each displayed claim still goes through citation validation and the groundedness judge using only its cited records.

#### GitHub evidence selection experiment

The isolated comparison used 32 paired questions across four mocked snapshots with 13 components each. The snapshots covered normal operation, partial and major outages, and maintenance. Questions covered overall status, exact names, paraphrases, affected products, incidents, and maintenance times. The benchmark fixed the external route, alternated arm order after warmup, and used the same local Qwen3 8B answer model and Llama 3.2 3B judge. No GitHub requests were made. Answers were reviewed against pre-specified facts and source IDs. A complete answer supplied the requested facts at the expected precision without a factual error or a conflicting item in a requested list.

| Metric | Keyword-filtered components | All transformed evidence |
| --- | ---: | ---: |
| Complete and correct final answers | 20/32 | 29/32 |
| All expected records available to the model | 22/32 | 32/32 |
| Final answers citing all expected source IDs | 22/32 | 30/32 |
| Abstentions | 2/32 | 1/32 |
| Mean records in generation context | 5.5 | 17.4 |
| Generation prompt tokens, total | 14,761 | 29,135 |
| All prompt and output tokens, including judging | 31,309 | 45,060 |
| Mean / p95 latency, generation through verification | 1.70 / 3.42 s | 1.75 / 3.66 s |

Full evidence recovered records for phrases such as “git pushes and clones,” “public REST endpoint,” and “cloud development environments.” The larger context nearly doubled generation prompt tokens, with about 51 ms additional mean latency in the warm local run. The assistant uses full evidence because the removed filter excluded essential records in ten cases. Full context still left a CI-runner paraphrase misidentified and cited to unrelated components, a degraded-products list that included partial outages, and a correct no-incident draft that the judge rejected. The synthetic snapshots measure this test workload. Latency and behavior can vary with live snapshot size, the models, and hardware.

The assistant treats both sources as reference data. External citations identify GitHub Status, the approved endpoint, the affected component, incident, maintenance item, or summary, and the UTC retrieval timestamp. Both source types pass through the same structured claim, citation, and groundedness checks. A timeout, malformed response, or failed HTTP request provides no outage evidence. When either required source is missing, a mixed question is withheld in full.

At the initial GitHub integration, all 16 mock-based regression tests passed, including HTTP errors, timeouts, redirects, malformed data, unsupported claims with valid external IDs, and missing evidence for a mixed question. With a fixed outage fixture, local Llama also reported the partial outage and rejected a claim of full Actions availability against a degraded Actions record. A separate live run returned cited answers for the VPN, GitHub availability, GitHub Actions, and the combined IT contact and GitHub question. It declined the Teams and revenue questions without contacting GitHub. The three live GitHub reads took 288–303 ms each. End-to-end time for those questions was 6.62–7.88 seconds, including routing, answer generation, and per-claim verification. Routing and verification remain model judgments and can misclassify, reject a supported answer, or accept an unsupported one.

After migration, all 20 existing regression tests passed. Both the all-Qwen pipeline and the default Qwen-and-Llama pipeline answered cited internal, external, and mixed questions against a fixed GitHub fixture and declined a Microsoft Teams status question without querying GitHub. The default pipeline also returned a component citation from the live GitHub endpoint. These checks cover structured output and integration on a small set. They do not measure general answer quality. [Migration checks and resource measurements](results/model_migration_checks.json)

## Groundedness experiment

[Llama run](results/groundedness_results.json) and [Qwen run](results/groundedness_results_qwen3_8b.json) include the expected and predicted verdicts, explanations or NLI scores, per-case time, and model metadata. Both runs use all 40 labelled cases in [groundedness_cases.json](groundedness_cases.json), evenly split between supported and unsupported claims. The evaluator checks the section snapshots against the indexed chunk text and original source locations before running. It supplies the validators with claims, cited section IDs and text, and quotations as applicable. Expected labels, rationales, categories, and case IDs are used only for scoring and reporting.

### Methods and model selection

- **Baseline** calls the assistant's existing citation validator to check that the cited section IDs exist.
- **LLM judge** runs Llama 3.2 3B or Qwen3 8B on the same claim and full cited sections. It returns a structured binary verdict with a one-sentence explanation. Both runs used the same prompt and schema, temperature zero, and seed 42. Qwen thinking was disabled.
- **NLI** uses the full cited sections joined in citation order as the premise and the claim as the hypothesis. Only an argmax of entailment counts as supported. Contradiction and neutral both count as unsupported. Input beyond the model token limit is recorded as an error.
- **Extractive** checks that each exact quote occurs in its cited section and that every cited section has at least one quote. It performs no semantic inference.

For NLI, I chose the quantized Xenova export of DeBERTa-v3-xsmall. The underlying English cross-encoder has 70.8 million parameters and was trained on SNLI and MultiNLI for the three required relations. The quantized weights are about 87 MB and run on CPU with two ONNX Runtime threads. The comparable quantized DeBERTa-v3-small export is about 172 MB. I used the smaller model to test CPU latency and avoid a PyTorch or Transformers dependency. The larger variant was considered on size and task fit and was not benchmarked. [xsmall model card](https://huggingface.co/cross-encoder/nli-deberta-v3-xsmall) · [xsmall ONNX files](https://huggingface.co/Xenova/nli-deberta-v3-xsmall/tree/2a4f614/onnx) · [small ONNX files](https://huggingface.co/Xenova/nli-deberta-v3-small/tree/main/onnx)

### Results

The positive class is **supported**. A false acceptance approves an unsupported claim and a false rejection declines a supported claim. All methods returned 40 verdicts with zero errors.

| Method | Accuracy | Precision | Recall | F1 | False acceptances / 20 | False rejections / 20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 50% | 50% | 100% | 66.7% | 20 | 0 |
| Llama judge | 95% | 100% | 90% | 94.7% | 0 | 2 |
| Qwen judge | 97.5% | 95.2% | 100% | 97.6% | 1 | 0 |
| NLI | 85% | 93.8% | 75% | 83.3% | 1 | 5 |
| Extractive | 50% | 50% | 100% | 66.7% | 20 | 0 |

| Method | Average per case | Total case time | Model loading | Total elapsed |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 0.008 ms | 0.320 ms | None | 0.386 ms |
| Llama judge | 285 ms | 11.401 s | 1.696 s | 13.328 s |
| Qwen judge | 851 ms | 34.030 s | 2.293 s | 36.548 s |
| NLI | 14.0 ms | 0.561 s | 0.541 s | 1.164 s |
| Extractive | 0.002 ms | 0.080 ms | None | 0.139 ms |

Case time is wall-clock validator time after setup. Total elapsed includes setup and loading. Both judge runs began with the model unloaded and measured the wall time of an explicit preload request. Ollama's mean prompt processing and generation time was 270 ms for Llama and 837 ms for Qwen. Both judges returned 40 valid outputs. NLI loading includes the tokenizer and ONNX session initialization. Error cases retain their error messages and timing and are excluded from classification metrics. The model-independent rows above show the original run; their verdicts reproduced in the Qwen run.

All 40 cases deliberately use authentic quotations and valid section IDs. Both structural checks therefore accepted every case. NLI's sole false acceptance, G33, approved a VPN gateway claim with about 0.694 entailment even though the cited connection-check section contains only the intranet address. NLI also rejected five supported claims as neutral, including paraphrases and multi-section claims. The judge declined two supported cases, G06 and G14, covering recurring installation errors and what to include in a software request.

**Recommendation.** Keep citation and quote checks as integrity checks. The local Llama judge is now a provisional semantic check. Continue evaluating it on held-out, human-reviewed samples of actual assistant outputs before relying on its verdicts for decisions where mistakes carry a cost. Model explanations and NLI scores can be wrong, and a model error should remain distinct from an unsupported verdict.

