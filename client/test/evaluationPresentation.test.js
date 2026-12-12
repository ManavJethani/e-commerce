import test from "node:test";
import assert from "node:assert/strict";

import { evidencePresentation, expectedRelevance, isRetrievalOnlyResult, retrievalProvenance, sourceExpectation } from "../src/evaluationPresentation.js";

test("missing source annotations display Not configured and evidence remains Unjudged", () => {
  const caseItem = { expected_sources: [], relevant_documents: {} };
  assert.equal(sourceExpectation(caseItem).label, "Not configured");
  assert.equal(expectedRelevance(caseItem, { id: "chunk-a" }), "Unjudged");
});

test("explicit negative source annotation displays No relevant source expected", () => {
  const caseItem = {
    retrieval_expectation: "no_relevant_source_expected",
    retrieval_expectation_reason: "The question is intentionally unsupported.",
  };
  assert.equal(sourceExpectation(caseItem).label, "No relevant source expected");
  assert.equal(expectedRelevance(caseItem, { id: "chunk-a" }), "Not relevant");
});

test("boolean negative annotation displays No relevant source expected with its reason", () => {
  const caseItem = {
    no_relevant_source_expected: true,
    no_relevant_source_reason: "No matching catalog entries were indexed.",
  };
  const expectation = sourceExpectation(caseItem);
  assert.equal(expectation.state, "no_relevant_source_expected");
  assert.equal(expectation.label, "No relevant source expected");
  assert.equal(expectation.reason, "No matching catalog entries were indexed.");
  assert.equal(expectedRelevance(caseItem, { id: "chunk-a" }), "Not relevant");
});

test("legacy empty source arrays do not prove no relevant source exists", () => {
  const caseItem = { expected_sources: [], relevant_documents: {} };
  assert.equal(sourceExpectation(caseItem).label, "Not configured");
  assert.equal(expectedRelevance(caseItem, { id: "chunk-a" }), "Unjudged");
});

test("retrieval provenance separates BM25, semantic, and combined sources", () => {
  assert.equal(retrievalProvenance({ retrieval_source: "bm25" }), "BM25");
  assert.equal(retrievalProvenance({ retrieval_source: "semantic" }), "Semantic");
  assert.equal(retrievalProvenance({ retrieval_sources: ["bm25", "semantic"] }), "BM25 + Semantic");
  assert.equal(retrievalProvenance({}), "Not recorded");
});

test("configured sources mark only configured IDs relevant", () => {
  const caseItem = { expected_sources: ["chunk-a"] };
  assert.equal(expectedRelevance(caseItem, { id: "chunk-a" }), "Relevant");
  assert.equal(expectedRelevance(caseItem, { id: "chunk-b" }), "Unjudged");
});

test("historical evidence without fused ranks displays Not recorded", () => {
  const view = evidencePresentation({}, { id: "chunk-a", retrieval_source: "semantic" });
  assert.equal(view.finalRank, "Not recorded");
  assert.equal(view.originalRank, "Not recorded");
  assert.equal(view.rerankerRank, "Not recorded");
});

test("retrieval-only runs mark generation as intentionally skipped", () => {
  assert.equal(isRetrievalOnlyResult({ retrieval_only: true }, {}), true);
  assert.equal(isRetrievalOnlyResult({}, { generation: "skipped" }), true);
  assert.equal(isRetrievalOnlyResult({}, {}), false);
});
