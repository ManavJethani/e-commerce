import { useEffect, useRef, useState } from "react";
import Plot from "react-plotly.js";
import { evidencePresentation, isRetrievalOnlyResult, sourceExpectation } from "./evaluationPresentation";

const welcome = {
  role: "assistant",
  content: "Hi! I’m ready to help. What would you like to talk about?",
};

async function readJsonResponse(response) {
  const contentType = response.headers.get("content-type") || "";
  const text = await response.text();
  if (!contentType.includes("application/json")) {
    throw new Error("The API returned HTML instead of JSON. Verify the Vite proxy and Node backend.");
  }
  try {
    return JSON.parse(text);
  } catch {
    throw new Error("The API returned invalid JSON.");
  }
}

const formatPrice = (price) => new Intl.NumberFormat("en-IN", {
  style: "currency",
  currency: "INR",
  maximumFractionDigits: 0,
}).format(price);

const judgeDimensions = [
  ["correctness", "Correctness"],
  ["faithfulness", "Faithfulness"],
  ["relevance", "Relevance"],
  ["completeness", "Completeness"],
  ["tool_accuracy", "Tool accuracy"],
];

const formatScore = (score) => Number.isFinite(score) ? `${score}/5` : "N/A";
const formatMetric = (value, digits = 4) => Number.isFinite(value) ? value.toFixed(digits) : "N/A";

export default function App() {
  const [messages, setMessages] = useState([welcome]);
  const [draft, setDraft] = useState("");
  const [isSending, setIsSending] = useState(false);
  const [error, setError] = useState("");
  const [activeTab, setActiveTab] = useState("chat");
  const [embeddingData, setEmbeddingData] = useState(null);
  const [embeddingLoading, setEmbeddingLoading] = useState(false);
  const [embeddingError, setEmbeddingError] = useState("");
  const [sampleSize, setSampleSize] = useState(2000);
  const [perplexity, setPerplexity] = useState(30);
  const [colorBy, setColorBy] = useState("source_type");
  const [categoryFilter, setCategoryFilter] = useState("All");
  const [evaluationDataset, setEvaluationDataset] = useState(null);
  const [evaluationRuns, setEvaluationRuns] = useState([]);
  const [evaluationRunning, setEvaluationRunning] = useState(false);
  const [evaluationError, setEvaluationError] = useState("");
  const [evaluationCategory, setEvaluationCategory] = useState("");
  const [evaluationLimit, setEvaluationLimit] = useState(10);
  const [evaluationJudge, setEvaluationJudge] = useState(false);
  const [evaluationRetrievalOnly, setEvaluationRetrievalOnly] = useState(false);
  const [selectedRun, setSelectedRun] = useState(null);
  const [selectedCase, setSelectedCase] = useState(null);
  const [compareRunId, setCompareRunId] = useState("");
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isSending]);

  async function loadEmbeddingProjection() {
    setEmbeddingLoading(true);
    setEmbeddingError("");
    try {
      const response = await fetch("/api/v1/visualization/embeddings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sample_size: sampleSize, perplexity, random_state: 42, color_by: colorBy }),
      });
      const data = await readJsonResponse(response);
      if (!response.ok) throw new Error(data.detail || "Unable to load embedding visualization.");
      setEmbeddingData(data);
      setCategoryFilter("All");
    } catch (requestError) {
      setEmbeddingError(requestError.message);
    } finally {
      setEmbeddingLoading(false);
    }
  }

  useEffect(() => {
    if (activeTab === "embeddings" && !embeddingData) loadEmbeddingProjection();
  }, [activeTab]);

  async function loadEvaluationData() {
    try {
      const [datasetResponse, runsResponse] = await Promise.all([
        fetch("/api/v1/evaluation/datasets/ecommerce_golden_v1"),
        fetch("/api/v1/evaluation/runs"),
      ]);
      const dataset = await readJsonResponse(datasetResponse);
      const runs = await readJsonResponse(runsResponse);
      if (!datasetResponse.ok) throw new Error(dataset.detail || "Unable to load dataset.");
      if (!runsResponse.ok) throw new Error(runs.detail || "Unable to load evaluation runs.");
      setEvaluationDataset(dataset);
      setEvaluationRuns(runs.runs || []);
      setSelectedRun((runs.runs || [])[0] || null);
    } catch (requestError) {
      setEvaluationError(requestError.message);
    }
  }

  async function startEvaluationRun() {
    setEvaluationRunning(true);
    setEvaluationError("");
    try {
      const response = await fetch("/api/v1/evaluation/runs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset_id: "ecommerce_golden_v1",
          category: evaluationCategory || null,
          max_cases: evaluationLimit,
          judge_enabled: evaluationJudge,
          retrieval_only: evaluationRetrievalOnly,
        }),
      });
      const run = await readJsonResponse(response);
      if (!response.ok) throw new Error(run.detail || "Evaluation run failed.");
      setSelectedRun(run);
      setEvaluationRuns((current) => [run, ...current]);
    } catch (requestError) {
      setEvaluationError(requestError.message);
    } finally {
      setEvaluationRunning(false);
    }
  }

  useEffect(() => {
    if (activeTab === "evaluation" && !evaluationDataset) loadEvaluationData();
  }, [activeTab]);

  async function sendMessage(event) {
    event.preventDefault();
    const text = draft.trim();
    if (!text || isSending) return;
    const nextMessages = [...messages, { role: "user", content: text }];
    setMessages(nextMessages);
    setDraft("");
    setError("");
    setIsSending(true);
    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ messages: nextMessages }),
      });
      const data = await readJsonResponse(response);
      if (!response.ok) throw new Error(data.error || "Something went wrong.");
      setMessages((current) => [...current, {
        role: "assistant",
        content: data.message,
        products: Array.isArray(data.products) ? data.products : [],
      }]);
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setIsSending(false);
    }
  }

  const figure = embeddingData?.figure;
  const filteredFigure = figure ? {
    ...figure,
    data: categoryFilter === "All"
      ? figure.data
      : (figure.data || []).filter((trace) => trace.name === categoryFilter),
  } : null;

  const categories = figure?.data?.map((trace) => trace.name) || [];
  const selectedResult = selectedCase
    ? selectedRun?.results?.find((result) => result.case_id === selectedCase.id) || null
    : null;

  return (
    <main className="app-shell">
      <nav className="app-nav" aria-label="Primary navigation">
        <button className={activeTab === "chat" ? "active" : ""} onClick={() => setActiveTab("chat")} type="button">Chat</button>
        <button className={activeTab === "embeddings" ? "active" : ""} onClick={() => setActiveTab("embeddings")} type="button">Embedding Explorer</button>
        <button className={activeTab === "evaluation" ? "active" : ""} onClick={() => setActiveTab("evaluation")} type="button">Evaluation Lab</button>
      </nav>
      {activeTab === "chat" && (
      <section className="chat-card" aria-label="Chat">
        <header><div><p className="eyebrow">AI ASSISTANT</p><h1>Chat with us</h1></div><button onClick={() => { setMessages([welcome]); setError(""); }} type="button">New chat</button></header>
        <div className="messages" aria-live="polite">
          {messages.map((message, index) => (
            <article className={`message ${message.role}`} key={`${message.role}-${index}`}>
              <span>{message.role === "assistant" ? "AI" : "You"}</span>
              <div className="message-body">
                <p>{message.content}</p>
                {message.products?.length > 0 && (
                  <div className="products-grid" aria-label="Recommended products">
                    {message.products.map((product) => {
                      const features = [
                        product.attributes?.color,
                        product.attributes?.size && `Size ${product.attributes.size}`,
                        ...(product.attributes?.features || []),
                        product.attributes?.connectivity,
                      ].filter(Boolean);

                      return (
                        <section className="product-card" key={product.productId}>
                          <div className="product-card-heading">
                            <div>
                              {product.category && <span className="product-category">{product.category}</span>}
                              <h2>{product.name}</h2>
                              {product.brand && <span className="product-brand">{product.brand}</span>}
                            </div>
                            <strong className="product-price">{formatPrice(product.price)}</strong>
                          </div>
                          {product.description && <p className="product-description">{product.description}</p>}
                          {features.length > 0 && (
                            <div className="product-features">
                              {features.map((feature) => <span key={feature}>{feature}</span>)}
                            </div>
                          )}
                          {product.inventory && (
                            <span className={`product-stock ${product.inventory.available ? "in-stock" : "out-of-stock"}`}>
                              {product.inventory.available
                                ? `${product.inventory.quantity} in stock`
                                : "Out of stock"}
                            </span>
                          )}
                        </section>
                      );
                    })}
                  </div>
                )}
              </div>
            </article>
          ))}
          {isSending && <article className="message assistant"><span>AI</span><p className="typing">Thinking<span>.</span><span>.</span><span>.</span></p></article>}
          <div ref={bottomRef} />
        </div>
        {error && <p className="error" role="alert">{error}</p>}
        <form onSubmit={sendMessage}><label className="sr-only" htmlFor="message">Your message</label><textarea id="message" value={draft} onChange={(event) => setDraft(event.target.value)} onKeyDown={(event) => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); sendMessage(event); } }} placeholder="Message the assistant..." rows="1" disabled={isSending} /><button className="send" disabled={!draft.trim() || isSending} aria-label="Send message" type="submit">↑</button></form>
      </section>
      )}
      {activeTab === "embeddings" && (
        <section className="embedding-card" aria-label="Embedding Explorer">
          <header>
            <div><p className="eyebrow">CHROMADB EMBEDDINGS</p><h1>Embedding Explorer</h1></div>
            <button onClick={loadEmbeddingProjection} disabled={embeddingLoading} type="button">
              {embeddingLoading ? "Computing…" : "Refresh / recompute"}
            </button>
          </header>
          <div className="embedding-controls">
            <label>Color by
              <select value={colorBy} onChange={(event) => setColorBy(event.target.value)}>
                <option value="source_type">Source type</option>
                <option value="category">Category</option>
                <option value="brand">Brand</option>
              </select>
            </label>
            <label>Sample size
              <select value={sampleSize} onChange={(event) => setSampleSize(Number(event.target.value))}>
                <option value={500}>500</option>
                <option value={1000}>1,000</option>
                <option value={2000}>2,000</option>
                <option value={3000}>3,000</option>
                <option value={5000}>5,000</option>
              </select>
            </label>
            <label>Perplexity
              <input type="number" min="5" max="500" value={perplexity} onChange={(event) => setPerplexity(Number(event.target.value))} />
            </label>
            <label>Category filter
              <select value={categoryFilter} onChange={(event) => setCategoryFilter(event.target.value)}>
                <option value="All">All</option>
                {categories.map((category) => <option key={category} value={category}>{category}</option>)}
              </select>
            </label>
          </div>
          {embeddingLoading && <div className="embedding-state" role="status">Computing t-SNE projection…</div>}
          {!embeddingLoading && embeddingError && <div className="embedding-state embedding-error" role="alert">{embeddingError}</div>}
          {!embeddingLoading && !embeddingError && embeddingData && filteredFigure && (
            <>
              <div className="embedding-summary">
                <span>{embeddingData.projected_points.toLocaleString()} points</span>
                <span>{embeddingData.original_embedding_dimensions}D → {embeddingData.projection_dimensions}D</span>
                <span>{embeddingData.total_indexed_documents.toLocaleString()} indexed</span>
              </div>
              <div className="plot-shell">
                <Plot
                  data={filteredFigure.data}
                  layout={{ ...filteredFigure.layout, autosize: true, height: undefined }}
                  config={{ responsive: true, displaylogo: false, modeBarButtonsToRemove: ["lasso2d", "select2d"] }}
                  style={{ width: "100%", height: "100%" }}
                  useResizeHandler
                />
              </div>
            </>
          )}
          {!embeddingLoading && !embeddingError && !embeddingData && <div className="embedding-state">No embedding projection available.</div>}
        </section>
      )}
      {activeTab === "evaluation" && (
        <section className="evaluation-card" aria-label="Evaluation Lab">
          <header>
            <div><p className="eyebrow">RAG + TOOL QUALITY</p><h1>Evaluation Lab</h1></div>
            <button onClick={loadEvaluationData} type="button">Refresh</button>
          </header>
          {evaluationError && <div className="embedding-state embedding-error" role="alert">{evaluationError}</div>}
          <div className="evaluation-layout">
            <aside className="evaluation-sidebar">
              <h2>Dataset</h2>
              {evaluationDataset ? (
                <>
                  <p className="evaluation-muted">{evaluationDataset.case_count} golden cases</p>
                  <div className="case-list">
                    {evaluationDataset.cases.map((caseItem) => (
                      <button key={caseItem.id} type="button" onClick={() => setSelectedCase(caseItem)}>
                        <strong>{caseItem.id}</strong>
                        <span>{caseItem.category}</span>
                        <small>{caseItem.expected_tool}</small>
                      </button>
                    ))}
                  </div>
                </>
              ) : <p className="evaluation-muted">Loading dataset…</p>}
            </aside>
            <div className="evaluation-main">
              <section className="metric-grid" aria-label="Overview metrics">
                <article><span>Golden cases</span><strong>{evaluationDataset?.case_count || 0}</strong></article>
                <article><span>Latest run</span><strong>{evaluationRuns[0]?.created_at ? new Date(evaluationRuns[0].created_at).toLocaleDateString() : "—"}</strong></article>
                <article><span>Success rate</span><strong>{selectedRun?.summary ? `${Math.round(selectedRun.summary.success_rate * 100)}%` : "—"}</strong></article>
                <article><span>Tool accuracy</span><strong>—</strong></article>
              </section>

              <section className="evaluation-controls" aria-label="Evaluation run controls">
                <label>Category
                  <select value={evaluationCategory} onChange={(event) => setEvaluationCategory(event.target.value)}>
                    <option value="">All categories</option>
                    {evaluationDataset?.cases ? [...new Set(evaluationDataset.cases.map((item) => item.category))].map((category) => <option key={category} value={category}>{category}</option>) : null}
                  </select>
                </label>
                <label>Max cases
                  <input type="number" min="1" max="40" value={evaluationLimit} onChange={(event) => setEvaluationLimit(Number(event.target.value))} />
                </label>
                <label className="evaluation-toggle"><input type="checkbox" checked={evaluationJudge} onChange={(event) => setEvaluationJudge(event.target.checked)} /> LLM judge</label>
                <label className="evaluation-toggle"><input type="checkbox" checked={evaluationRetrievalOnly} onChange={(event) => setEvaluationRetrievalOnly(event.target.checked)} /> Retrieval only</label>
                <button onClick={startEvaluationRun} disabled={evaluationRunning} type="button">{evaluationRunning ? "Running…" : "Run evaluation"}</button>
              </section>

              {selectedRun && (
                <section className="run-results">
                  <div className="run-heading">
                    <div><p className="eyebrow">LATEST / SELECTED RUN</p><div className="run-title"><h2>{selectedRun.run_id}</h2>{selectedRun.retrieval_only && <span className="retrieval-only-badge">Retrieval-only</span>}</div>{selectedRun.retrieval_only && <p className="retrieval-only-note">Retrieval-only: answer generation and LLM judging were intentionally skipped.</p>}</div>
                    <select value={compareRunId} onChange={(event) => setCompareRunId(event.target.value)}>
                      <option value="">Compare with run…</option>
                      {evaluationRuns.filter((run) => run.run_id !== selectedRun.run_id).map((run) => <option key={run.run_id} value={run.run_id}>{run.run_id}</option>)}
                    </select>
                  </div>
                  <div className="result-table-wrap">
                    <table className="result-table">
                      <thead><tr><th>Case</th><th>Category</th><th>Status</th><th>Tool</th><th>Judge</th><th>Action</th></tr></thead>
                      <tbody>
                        {selectedRun.results?.map((result) => (
                          <tr key={result.case_id}>
                            <td>{result.case_id}</td><td>{result.category}</td><td>{result.status}</td>
                            <td>{result.tool_trace?.[0]?.tool || "—"}</td>
                            <td>{result.judge?.overall_weighted_score?.toFixed?.(2) || "—"}</td>
                            <td><button type="button" onClick={() => setSelectedCase(evaluationDataset?.cases?.find((item) => item.id === result.case_id))}>Inspect</button></td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  {compareRunId && <p className="evaluation-muted">Comparison selected: {compareRunId}</p>}
                </section>
              )}

              {selectedCase && (
                <section className="case-detail">
                  <div className="case-detail-heading">
                    <div><p className="eyebrow">CASE INSPECTION</p><h2>{selectedCase.id}</h2></div>
                    <span className={`case-status ${selectedResult?.status || "not-run"}`}>{selectedResult?.status || "Not in selected run"}</span>
                  </div>

                  {selectedResult ? (
                    <>
                      {isRetrievalOnlyResult(selectedRun, selectedResult) && <div className="retrieval-only-banner"><strong>Retrieval-only run</strong><span>Answer generation and LLM judging were intentionally skipped.</span></div>}
                      <section className="inspection-section" aria-labelledby="score-summary-heading">
                        <h3 id="score-summary-heading">Score summary</h3>
                        <div className="score-grid">
                          <article className="score-card overall-score"><span>Overall</span><strong>{formatScore(selectedResult.judge?.overall_weighted_score)}</strong></article>
                          {judgeDimensions.map(([key, label]) => (
                            <article className="score-card" key={key}>
                              <span>{label}</span><strong>{formatScore(selectedResult.judge?.[key]?.score)}</strong>
                              {Number.isFinite(selectedResult.judge?.[key]?.score) && <div className="score-track" aria-hidden="true"><span style={{ width: `${Math.max(0, Math.min(5, selectedResult.judge[key].score)) * 20}%` }} /></div>}
                            </article>
                          ))}
                        </div>
                        {selectedResult.judge ? <div className="judge-details">
                          {judgeDimensions.map(([key, label]) => {
                            const dimension = selectedResult.judge?.[key];
                            if (!dimension) return null;
                            return <details key={key}><summary>{label} · {formatScore(dimension.score)}</summary><p>{dimension.explanation || "No explanation provided."}</p><p className="judge-evidence"><strong>Evidence:</strong> {dimension.evidence || "N/A"}</p></details>;
                          })}
                        </div> : <p className="inspection-empty">{isRetrievalOnlyResult(selectedRun, selectedResult) ? "Judge dimensions are intentionally N/A — answer generation and LLM judging were skipped." : "This result was not judged."}</p>}
                      </section>

                      <details className="inspection-section" open>
                        <summary><h3>Generated answer and golden reference</h3></summary>
                        <div className="answer-comparison">
                          <article className="answer-panel actual-answer"><span>Actual generated answer</span><p>{selectedResult.actual_answer || (isRetrievalOnlyResult(selectedRun, selectedResult) ? "Not generated — retrieval-only run." : "No answer generated.")}</p></article>
                          <article className="answer-panel reference-answer"><span>Reference answer</span><p>{selectedCase.reference_answer || "N/A"}</p></article>
                        </div>
                        <div className="original-query"><strong>Original query</strong><p>{selectedCase.input_message || "Not recorded"}</p></div>
                        <div className="golden-expectations">
                          <div><strong>Required facts</strong>{selectedCase.required_facts?.length ? <ul>{selectedCase.required_facts.map((fact) => <li key={fact}>{fact}</li>)}</ul> : <p>N/A</p>}</div>
                          <div><strong>Source expectation</strong><p>{sourceExpectation(selectedCase).label}</p>{sourceExpectation(selectedCase).reason && <p>{sourceExpectation(selectedCase).reason}</p>}</div>
                          <div><strong>Expected tool</strong><p>{selectedCase.expected_tool || "N/A"}</p></div>
                          <div><strong>Expected arguments</strong><pre>{JSON.stringify(selectedCase.expected_tool_arguments || {}, null, 2)}</pre></div>
                        </div>
                      </details>

                      <details className="inspection-section" open>
                        <summary><h3>Tool execution trace</h3><span>{selectedResult.tool_trace?.length || 0} call(s)</span></summary>
                        {selectedResult.tool_trace?.length ? <div className="trace-list">{selectedResult.tool_trace.map((trace, index) => (
                          <article className="trace-card" key={trace.call_id || `${trace.tool}-${index}`}>
                            <div className="trace-heading"><strong>{trace.tool || "Unknown tool"}</strong><span className={trace.ok ? "trace-ok" : "trace-error"}>{trace.ok ? "Succeeded" : "Failed"}</span></div>
                            <dl>
                              <div><dt>Call ID</dt><dd>{trace.call_id || "N/A"}</dd></div>
                              <div><dt>Arguments</dt><dd><pre>{JSON.stringify(trace.arguments ?? {}, null, 2)}</pre></dd></div>
                              <div><dt>Returned data</dt><dd><pre>{trace.data == null ? "N/A" : JSON.stringify(trace.data, null, 2)}</pre></dd></div>
                              {trace.error && <div><dt>Error</dt><dd className="trace-error-text">{typeof trace.error === "string" ? trace.error : JSON.stringify(trace.error)}</dd></div>}
                            </dl>
                          </article>
                        ))}</div> : <p className="inspection-empty">No tool was called for this case.</p>}
                      </details>

                      <details className="inspection-section">
                        <summary><h3>Retrieval evidence</h3><span>{selectedResult.retrieved_evidence?.length || 0} document(s)</span></summary>
                        {selectedResult.retrieved_evidence?.length ? <div className="evidence-list">{selectedResult.retrieved_evidence.map((evidence, index) => (
                          <article className="evidence-card" key={evidence.id || index}>
                            {(() => {
                              const view = evidencePresentation(selectedCase, evidence);
                              return <>
                            <div className="evidence-heading"><strong>{view.chunkId}</strong><span>Expected relevance: {view.relevance}</span></div>
                            <div className="evidence-metrics">
                              <span>Original rank: {view.originalRank}</span><span>Provenance: {view.provenance}</span><span>Source ranks: {view.sourceRanks ? Object.entries(view.sourceRanks).map(([source, rank]) => `${source} ${rank}`).join(" · ") : "Not recorded"}</span><span>Reranker rank: {view.rerankerRank}</span><span>Final fused rank: {view.finalRank}</span>
                              <span>RRF: {formatMetric(evidence.rrf_score, 6)}</span><span>Reranker score: {formatMetric(evidence.reranker_score)}</span>
                              {Number.isFinite(evidence.distance) && <span>Distance: {formatMetric(evidence.distance)}</span>}
                            </div>
                            <details><summary>Document preview</summary><p>{evidence.document || "No document content."}</p></details>
                              </>;
                            })()}
                          </article>
                        ))}</div> : <p className="inspection-empty">No retrieval evidence was persisted for this case.</p>}
                      </details>
                    </>
                  ) : <section className="inspection-section"><h3>Golden case</h3><p className="inspection-empty">This case has no persisted result in the selected run. Select a result from the table to inspect its execution.</p><article className="answer-panel reference-answer"><span>Reference answer</span><p>{selectedCase.reference_answer}</p></article></section>}
                </section>
              )}
            </div>
          </div>
        </section>
      )}
    </main>
  );
}
