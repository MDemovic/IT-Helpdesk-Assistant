# Architecture and design — AI helpdesk assistant

## 1. What the assistant should do

The goal of the project is to help employees find reliable answers across several internal IT documents without having to search through them manually. The assistant should show where its information comes from, retrieve current information from an external API when needed, and say when it cannot answer reliably.

The small prototype uses five generated company documents covering VPN setup, passwords, software, onboarding and IT support. It is worth noting that these documents are relatively simple and well-structured compared to real-world enterprise documents. GitHub Status serves as an example of a live external information source.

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

A low-code platform could be a good choice when approved connectors, identity management and monitoring are already available, or when faster initial development is needed. I chose a code-first approach because it gives me more control over retrieval, citations and verification, as well as the flexibility to test different approaches. The trade-off is increased development complexity and maintenance effort.

## 3. Documents and knowledge management

The original documents remain the source of truth. They are split into meaningful sections, and each section is stored with its text, source path, heading and line numbers.

Since the documents are already well-structured, I chose to use their existing headings as chunk boundaries rather than splitting the text into fixed-size chunks. I experimented with grouping adjacent sections based on shared vocabulary, using an LLM to determine which sections belong together, and keeping each section separate. The last approach provided the best balance between retrieval quality, implementation simplicity and processing time for this knowledge base.

When documents change, the index is rebuilt from the current collection, including additions, edits and deletions. The assistant checks retrieved text and line ranges against the original documents before using them.

For a real enterprise knowledge base, We would have to consider different document types, so probably its own preprocessing layer. We would assign a responsible owner to each source, and track versions, approval status, effective dates and access permissions. Updates should be validated before publication, with the ability to roll back to a previous index. 

Larger collections would also require further evaluation of both chunking strategies and retrieval methods.

## 4. External API integration

The assistant can check whether a question requires internal documents, live GitHub status, both sources, or something outside its capabilities.

I tested several routing approaches ([see evaluation results](../evaluations/README.md#intent-routing-and-github-status)). The final implementation asks the model to identify the individual requirements of a question, while Python makes the final decision. If any part of the request is identified as unsupported, the entire request is rejected. This is a conservative approach chosen for the prototype. A more flexible solution could decompose the request into individual subquestions, classify them separately and answer the supported ones while informing the user which parts cannot be answered.

The GitHub integration uses a fixed, read-only API endpoint. Python validates the response and converts it into evidence with source references and retrieval timestamps. I removed keyword-based filtering after testing showed that it could hide relevant information when users used synonyms. The assistant now receives all validated status records.

## 5. Security, permissions and governance

The prototype runs its models locally. User questions and internal documents are not sent to GitHub. External access is restricted to a predefined endpoint, with timeouts, response size limits and data validation. The application controls the API call rather than allowing the model to choose arbitrary URLs or execute actions. The prompts instruct the models to treat retrieved content as reference data rather than instructions. This helps mitigate prompt injection but does not eliminate the risk.

The prototype currently relies on local operating system permissions and does not implement user authentication or document-level access control.

For an enterprise deployment, I would consider the following:

- **Identity and access management:** We could use the organization's existing identity provider to authenticate users and determine their group memberships and permissions. We would then extend the existing metadata with document access permissions and filter documents during retrieval, before passing them to the model.

- **Data protection:** To protect sensitive data, we would use locally hosted models or approved cloud providers, depending on the sensitivity of the information. We would also encrypt stored data and communication between components, manage credentials securely and restrict external API access to approved endpoints, similar to how we handle the GitHub Status endpoint in the prototype.

- **Knowledge ownership:** Assign responsibility for approving, reviewing, updating and removing documents.

- **Auditability:** We would introduce structured audit logging to track user requests, routing decisions, accessed document IDs and versions, external API calls and verification outcomes. We would then store these records centrally with restricted access and defined retention policies, while avoiding unnecessary storage of sensitive information.

The specific security requirements would largely depend on the organization's existing infrastructure, internal policies and regulatory requirements.

## 6. Preventing hallucinations and handling uncertainty

Since a model can cite a real document while making a statement that the document does not support, the assistant checks answers in stages:

1. Verify that retrieved internal evidence matches the original documents by comparing the text and line ranges.
2. Require the answer model to attach evidence IDs to each claim and validate those IDs in Python.
3. Ask a separate language model to check whether each claim follows from its cited evidence. We use a different model to reduce the risk of shared reasoning errors between generation and verification.

If a check fails, the assistant withholds the answer. A question requiring both internal and external information must also cite both types of evidence.

I compared simple citation checks, exact quotation matching, a natural language inference model and LLM-based verification. I selected Llama as the verifier because it rejected all unsupported claims in the initial 40-case benchmark, although it also rejected two valid claims. I consider rejecting a supported claim preferable to accepting an unsupported one for this use case. Llama also introduced less latency than Qwen.

Later tests showed that the verifier can still make mistakes. The system uses these checks to decide when to abstain rather than relying on a calibrated confidence score.

## 7. Testing and monitoring

I use conventional regression tests to check the application logic and separate AI evaluations to measure the quality of retrieval, routing and answers. The main experiments informed these decisions:

| Area | Finding |
| --- | --- |
| Chunking | Individual sections improved retrieval precision from 23.6% to 35%, with recall decreasing from 100% to 95% across 20 questions. |
| Routing | On 150 test questions, the final approach reduced unsupported requests accepted from 27/60 to 13/60, but rejected 6 rather than 3 of 90 supported requests. |
| External evidence | Providing all status records improved correct and complete answers from 20/32 to 29/32 in simulated API scenarios. |
| Verification | Llama achieved 95% accuracy with no unsupported claims accepted in the 40-case synthetic benchmark. |

The [evaluation guide](../evaluations/README.md) contains the detailed comparisons and their limitations.

I also manually tested the assistant's behaviour, error handling and user experience.

In production, I would introduce a centralized monitoring system to collect structured logs and evaluation metrics from the assistant. I would track answer correctness, routing errors, abstention rates, response times, resource consumption and API failures.

These metrics could be visualized through dashboards, with alerts when predefined thresholds are exceeded. Answer correctness would require regular evaluation and human review, since the verifier itself can make mistakes.

I would also rerun the evaluations after changes to the models, prompts or knowledge base to detect potential regressions.