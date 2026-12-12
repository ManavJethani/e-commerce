const PROVENANCE_LABELS = { bm25: "BM25", semantic: "Semantic" };

export function retrievalProvenance(evidence) {
  const sources =
    Array.isArray(evidence?.retrieval_sources) && evidence.retrieval_sources.length
      ? evidence.retrieval_sources
      : (evidence?.retrieval_source ? [evidence.retrieval_source] : []);
  if (!sources.length) return "Not recorded";
  return [...new Set(sources)].map((source) => PROVENANCE_LABELS[source] || source).join(" + ");
}

export function sourceExpectation(caseItem) {
  const explicitNegative =
    caseItem?.retrieval_expectation === "no_relevant_source_expected" ||
    caseItem?.no_relevant_source_expected === true;
  const configuredIds = new Set([
    ...(caseItem?.expected_sources || []),
    ...Object.keys(caseItem?.relevant_documents || {}),
  ]);

  if (explicitNegative) {
    return {
      state: "no_relevant_source_expected",
      label: "No relevant source expected",
      reason:
        caseItem?.retrieval_expectation_reason ||
        caseItem?.no_relevant_source_reason ||
        "Explicit negative retrieval expectation.",
      ids: configuredIds,
    };
  }
  if (configuredIds.size) {
    return { state: "configured", label: "Configured", reason: null, ids: configuredIds };
  }
  return { state: "not_configured", label: "Not configured", reason: null, ids: configuredIds };
}

export function expectedRelevance(caseItem, evidence) {
  const expectation = sourceExpectation(caseItem);
  if (expectation.state === "no_relevant_source_expected") return "Not relevant";
  if (expectation.state === "configured") {
    return expectation.ids.has(evidence?.id) ? "Relevant" : "Unjudged";
  }
  return "Unjudged";
}

export function evidencePresentation(caseItem, evidence) {
  return {
    chunkId: evidence?.id || "Not recorded",
    relevance: expectedRelevance(caseItem, evidence),
    originalRank: Number.isFinite(evidence?.rank) ? evidence.rank : "Not recorded",
    provenance: retrievalProvenance(evidence),
    sourceRanks: evidence?.source_ranks && Object.keys(evidence.source_ranks).length
      ? evidence.source_ranks
      : null,
    rerankerRank: Number.isFinite(evidence?.reranker_rank) ? evidence.reranker_rank : "Not recorded",
    finalRank: Number.isFinite(evidence?.final_rank) ? evidence.final_rank : "Not recorded",
  };
}

export function isRetrievalOnlyResult(run, result) {
  return Boolean(run?.retrieval_only || result?.generation === "skipped");
}
