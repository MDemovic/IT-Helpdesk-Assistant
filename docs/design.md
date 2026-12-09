# Architecture and design — AI helpdesk assistant

## 1. What the assistant should do

The goal is to help employees find reliable answers across several internal IT documents without having to search through them manually. The assistant should show where its information comes from, retrieve current information from an external API when needed, and say when it cannot answer reliably.

I built a small prototype using five fictional company documents covering VPN setup, passwords, software, onboarding and IT support. GitHub Status serves as an example of a live external information source. The assistant can explain procedures and check public service status, but it cannot reset accounts, access private GitHub data or check live internal outages.

## 2. Architecture and choice of approach

I chose a code-first solution based on retrieval-augmented generation (RAG). Instead of relying on what a language model learned during training, the application gives it relevant information from trusted sources when a question is asked. This makes answers easier to update and trace back to their sources.

```mermaid
flowchart TD
    D[Company documents] --> P[Prepare and index documents]
    P --> DB[Searchable knowledge base]
    Q[Employee question] --> R[Identify required information]
    R -->|Internal or both| DB
    R -->|External or both| API[Read-only external API]
    R -->|Outside scope| N[Explain why an answer cannot be given]
    DB --> E[Gather and validate evidence]
    API --> E
    E --> A[Generate answer with sources]
    A --> V[Verify claims and citations]
    V -->|Checks pass| Y[Show cited answer]
    V -->|Checks fail| N
    E -->|Required evidence unavailable| N
```

The prototype uses Python, LangChain for document splitting, MiniLM and ChromaDB for document search, and two local language models through Ollama. Qwen3 8B interprets questions and generates answers; Llama 3.2 3B verifies the generated claims.

A low-code platform could be a good choice where approved connectors, identity management and monitoring are already available. I chose code-first because it gives me more control over retrieval, citations, verification and testing different approaches. The trade-off is that more development and maintenance are required. In a bank, I would also consider using approved managed services rather than building every component from scratch.

## 3. Documents and knowledge management

The original documents remain the source of truth. They are split into meaningful sections, and each section is stored with its text, source path, heading and line numbers. An embedding represents its meaning numerically so the system can find relevant sections even when users phrase questions differently from the documents.

I compared grouping sections using shared vocabulary, letting an LLM decide how to group them, and keeping each section separate. For this small, consistently structured knowledge base, the final option offered a good balance between retrieval quality and simplicity. It also avoids extra LLM calls during document preparation.

When documents change, the index is rebuilt from the current collection, including additions, edits and deletions. The assistant checks retrieved text and line ranges against the original documents before using them.

For a real enterprise knowledge base, I would add support for PDFs and scanned documents, assign a responsible owner to each source, and track versions, approval status, effective dates and access permissions. Updates should be validated before publication, with the ability to roll back to a previous index. Larger collections would also require further evaluation of search methods.

## 4. External API integration

The assistant first determines whether a question requires internal documents, live GitHub status, both sources, or something outside its capabilities.

I tested several routing approaches. The final implementation asks the model to identify the individual requirements of a question, while Python makes the final decision. If any essential part is unsupported, the assistant rejects the request. This reduces the risk of confusing a familiar topic with an action the assistant cannot perform.

The GitHub integration uses a fixed, read-only API endpoint. Python validates the response and converts it into evidence with source references and retrieval timestamps. I removed keyword-based filtering after testing showed that it could hide relevant information when users used synonyms. The assistant now receives all validated status records.

## 5. Security, permissions and governance

The prototype runs its models locally. User questions and internal documents are not sent to GitHub. External access is restricted to the predefined endpoint, with timeouts, response size limits and data validation. The application controls the API call rather than allowing the model to choose arbitrary URLs or execute actions. Prompts treat retrieved content as data, although this alone cannot eliminate prompt injection.

For a banking deployment, additional controls would be essential:

- **Identity and access:** Authenticate employees and retrieve only documents they are authorized to see, before any information reaches the model.
- **Data protection:** Use approved infrastructure, encryption, restricted network access and appropriate data classification.
- **Knowledge ownership:** Assign owners to approve, review, correct and withdraw documents.
- **Governance:** Maintain audit records of access, evidence and system decisions, with controlled retention and access to logs.

These are proposed production controls. The prototype currently relies on local operating system permissions and does not implement employee authentication or document-level authorization.

## 6. Preventing hallucinations and handling uncertainty

Providing a citation is not enough: a model can cite a real document while making a statement that the document does not support.

The assistant therefore checks answers in stages:

1. Verify that retrieved internal evidence matches the original documents.
2. Require the answer model to attach evidence IDs to each claim, and validate those IDs in Python.
3. Ask a separate language model to check whether each claim follows from its cited evidence.

If a check fails, the assistant withholds the answer. A question requiring both internal and external information must also cite both types of evidence. A failed API call is not treated as proof of a service outage.

I compared simple citation checks, exact quotation matching, a natural language inference model and LLM-based verification. I selected Llama as the verifier because it rejected all unsupported claims in the initial 40-case benchmark, although it also rejected two valid claims. Later tests showed that it can still make mistakes. The system uses these checks to decide when to abstain rather than claiming to have a calibrated confidence score.

## 7. Testing and monitoring

I use conventional regression tests to check the application logic and separate AI evaluations to measure the quality of retrieval, routing and answers. The main experiments informed these decisions:

| Area | Finding |
| --- | --- |
| Chunking | Individual sections improved retrieval precision from 23.6% to 35%, with recall decreasing from 100% to 95% across 20 questions. |
| Routing | On 150 test questions, the final approach reduced unsupported requests accepted from 27/60 to 13/60, but rejected 6 rather than 3 of 90 supported requests. |
| External evidence | Providing all status records improved correct and complete answers from 20/32 to 29/32 in simulated API scenarios. |
| Verification | Llama achieved 95% accuracy with no unsupported claims accepted in the 40-case synthetic benchmark. |

The [evaluation guide](../evaluations/README.md) contains the detailed comparisons and their limitations.

In production, I would monitor answer correctness, citation quality, retrieval coverage, incorrect routing and abstention rates, response times, resource usage and API failures. Human-reviewed samples are important because the verifier itself is not always correct. Monitoring should avoid recording sensitive questions or document contents by default.

## 8. From prototype to production

The current solution demonstrates the design using a small fictional knowledge base and limited, largely synthetic evaluations. It is not proof of production reliability. Some historical experiments also cannot be replayed exactly because their temporary test data and scripts were removed.

I would start with a restricted read-only pilot using approved documents and representative employee questions. Before wider deployment, I would validate access controls, test malicious inputs and failure scenarios, establish quality and latency requirements, and provide a clear escalation path to IT staff.

The main principle is that the assistant should be useful without pretending to know more than its available evidence supports.
