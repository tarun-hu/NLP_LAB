"""
Transformer-Based Question Answering Engine for DocuMind.
Uses:
- deepset/bert-base-cased-squad2 (AutoTokenizer + AutoModelForQuestionAnswering)
- Fast vectorized PyTorch tensor inference with SQuAD 2.0 joint probability scoring
- Context grounding, source attribution, and unanswerability detection
- SQuAD 2.0 evaluation runner
"""

import os
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForQuestionAnswering
from documind.embeddings import VectorStore
from documind.chunking import TextChunk
from shared.utils import get_logger

logger = get_logger("QAEngine")

DEFAULT_QA_MODEL = "deepset/bert-base-cased-squad2"


class DocuMindQA:
    """
    Extractive Document Question Answering Engine using deepset/bert-base-cased-squad2.
    Computes exact answer spans and handles unanswerable questions using [CLS] null-scores.
    """
    def __init__(
        self,
        qa_model_name: str = DEFAULT_QA_MODEL,
        vector_store: Optional[VectorStore] = None,
        confidence_threshold: float = 0.05,
    ):
        self.qa_model_name = qa_model_name
        self.confidence_threshold = confidence_threshold
        self.vector_store = vector_store or VectorStore()

        logger.info(f"Loading BERT QA model and tokenizer: {qa_model_name}...")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(qa_model_name)
        self.model = AutoModelForQuestionAnswering.from_pretrained(qa_model_name)
        self.model.to(self.device)
        self.model.eval()
        logger.info(f"BERT QA model loaded successfully on device: {self.device}")

    def predict_span(
        self,
        question: str,
        context: str,
        max_answer_len: int = 50,
    ) -> Dict[str, Any]:
        """
        Extract the best answer span from context using vectorized softmax outer product.
        Correctly evaluates the [CLS] null token to detect impossible/unanswerable questions.
        """
        if not context.strip() or not question.strip():
            return {"answer": "", "score": 0.0, "null_score": 1.0, "is_answerable": False, "start": 0, "end": 0}

        inputs = self.tokenizer(
            question,
            context,
            max_length=384,
            truncation="only_second",
            return_offsets_mapping=True,
            return_tensors="pt",
        )

        offset_mapping = inputs.pop("offset_mapping")[0]
        sequence_ids = inputs.sequence_ids(0)
        seq_len = len(sequence_ids)

        # Move to model device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            start_probs = torch.softmax(outputs.start_logits[0], dim=-1)
            end_probs = torch.softmax(outputs.end_logits[0], dim=-1)

        # Compute joint probability matrix (seq_len x seq_len)
        scores = torch.outer(start_probs, end_probs)
        null_prob = float(scores[0, 0].item())

        # Create mask: only valid spans within context (sequence_id == 1) and 0 <= end - start <= max_answer_len
        context_mask = torch.tensor([1 if s == 1 else 0 for s in sequence_ids], device=self.device)
        valid_matrix = torch.outer(context_mask, context_mask).bool()

        # Enforce start <= end <= start + max_answer_len
        triu_mask = torch.triu(torch.ones((seq_len, seq_len), device=self.device, dtype=torch.bool))
        max_len_mask = torch.tril(torch.ones((seq_len, seq_len), device=self.device, dtype=torch.bool), diagonal=max_answer_len)
        
        valid_spans = valid_matrix & triu_mask & max_len_mask
        scores[~valid_spans] = -1.0

        best_flat_idx = torch.argmax(scores)
        best_start = int(best_flat_idx // seq_len)
        best_end = int(best_flat_idx % seq_len)
        best_span_prob = float(scores[best_start, best_end].item())

        if best_span_prob <= 0.0:
            return {"answer": "", "score": 0.0, "null_score": null_prob, "is_answerable": False, "start": 0, "end": 0}

        # Extract character offsets
        start_char = int(offset_mapping[best_start][0])
        end_char = int(offset_mapping[best_end][1])
        extracted_answer = context[start_char:end_char].strip()

        # Answerability calibration:
        # (1.0 - null_prob) represents the model's confidence that an answer exists in context.
        # For completely unanswerable questions, null_prob is > 0.98.
        answer_presence_confidence = float(np.clip(1.0 - null_prob, 0.0, 1.0))
        is_answerable = (
            len(extracted_answer) > 0
            and answer_presence_confidence >= self.confidence_threshold
            and best_span_prob > 1e-5
        )

        return {
            "answer": extracted_answer,
            "score": round(answer_presence_confidence, 4),
            "span_prob": round(best_span_prob, 6),
            "null_score": round(null_prob, 4),
            "is_answerable": is_answerable,
            "start": start_char,
            "end": end_char,
        }

    def answer_query(
        self,
        query: str,
        top_k: int = 4,
    ) -> Dict[str, Any]:
        """
        Answer a user question grounded in uploaded PDF documents.
        """
        if self.vector_store.total_chunks == 0:
            return {
                "question": query,
                "answer": "No documents uploaded. Please upload a PDF document first.",
                "confidence": 0.0,
                "is_answerable": False,
                "source_doc": "None",
                "page_number": 0,
                "supporting_context": "",
                "similarity_score": 0.0,
                "candidate_answers": [],
            }

        retrieved = self.vector_store.search(query, top_k=top_k)
        if not retrieved:
            return {
                "question": query,
                "answer": "I could not find any relevant text in the uploaded document(s) to answer this question.",
                "confidence": 0.0,
                "is_answerable": False,
                "source_doc": "None",
                "page_number": 0,
                "supporting_context": "",
                "similarity_score": 0.0,
                "candidate_answers": [],
            }

        candidate_answers = []
        for chunk, sim_score in retrieved:
            try:
                span_res = self.predict_span(question=query, context=chunk.text)
                candidate_answers.append({
                    "answer": span_res["answer"],
                    "confidence": span_res["score"],
                    "null_score": span_res["null_score"],
                    "is_answerable": span_res["is_answerable"],
                    "similarity_score": sim_score,
                    "source_doc": chunk.doc_name,
                    "page_number": chunk.page_number,
                    "supporting_context": chunk.text,
                    "start": span_res["start"],
                    "end": span_res["end"],
                    # Combined ranking: QA confidence + cosine similarity
                    "ranking_score": span_res["score"] * 0.6 + max(0.0, sim_score) * 0.4,
                })
            except Exception as e:
                logger.warning(f"QA error on chunk {chunk.chunk_id}: {e}")

        if not candidate_answers:
            return {
                "question": query,
                "answer": "The answer to your question could not be found in the provided document(s).",
                "confidence": 0.0,
                "is_answerable": False,
                "source_doc": "None",
                "page_number": 0,
                "supporting_context": "",
                "similarity_score": 0.0,
                "candidate_answers": [],
            }

        # Select best answerable candidate
        valid_candidates = [c for c in candidate_answers if c["is_answerable"] and len(c["answer"]) > 0]

        if valid_candidates:
            valid_candidates.sort(key=lambda x: x["ranking_score"], reverse=True)
            best = valid_candidates[0]
            is_answerable = True
            final_answer = best["answer"]
        else:
            candidate_answers.sort(key=lambda x: x["confidence"], reverse=True)
            best = candidate_answers[0]
            is_answerable = False
            final_answer = "The answer to your question could not be found in the provided document(s)."

        return {
            "question": query,
            "answer": final_answer,
            "confidence": round(best["confidence"], 4),
            "is_answerable": is_answerable,
            "source_doc": best["source_doc"] if is_answerable else "N/A",
            "page_number": best["page_number"] if is_answerable else 0,
            "supporting_context": best["supporting_context"] if is_answerable else "",
            "similarity_score": round(best["similarity_score"], 4),
            "candidate_answers": candidate_answers,
        }

    def evaluate_squad_sample(self, sample_items: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Evaluate BERT QA on SQuAD 2.0 validation samples.
        """
        total = len(sample_items)
        if total == 0:
            return {}

        exact_matches = 0
        f1_scores = 0.0
        correct_unanswerable = 0
        total_unanswerable = 0
        total_answerable = 0

        for item in sample_items:
            question = item["question"]
            context = item["context"]
            gold_answers = item["answers"]["text"]
            is_gold_unanswerable = len(gold_answers) == 0

            if is_gold_unanswerable:
                total_unanswerable += 1
            else:
                total_answerable += 1

            span = self.predict_span(question=question, context=context)
            pred = span["answer"].strip()
            pred_is_unanswerable = not span["is_answerable"] or (len(pred) == 0)

            if is_gold_unanswerable:
                if pred_is_unanswerable:
                    correct_unanswerable += 1
                    exact_matches += 1
                    f1_scores += 1.0
            else:
                if not pred_is_unanswerable:
                    em = any(pred.lower() == gold.lower().strip() for gold in gold_answers)
                    if em:
                        exact_matches += 1
                    best_f1 = max(
                        self._compute_token_f1(pred, gold) for gold in gold_answers
                    )
                    f1_scores += best_f1

        return {
            "total_evaluated": total,
            "answerable_count": total_answerable,
            "unanswerable_count": total_unanswerable,
            "exact_match": round(exact_matches / total * 100, 2),
            "f1_score": round(f1_scores / total * 100, 2),
            "unanswerable_accuracy": round((correct_unanswerable / total_unanswerable * 100) if total_unanswerable else 0.0, 2),
        }

    @staticmethod
    def _compute_token_f1(pred: str, gold: str) -> float:
        """Compute token-level F1 score between prediction and ground truth."""
        pred_tokens = pred.lower().split()
        gold_tokens = gold.lower().split()
        if not pred_tokens or not gold_tokens:
            return 1.0 if pred_tokens == gold_tokens else 0.0

        common = set(pred_tokens) & set(gold_tokens)
        if not common:
            return 0.0

        prec = len(common) / len(pred_tokens)
        rec = len(common) / len(gold_tokens)
        return (2 * prec * rec) / (prec + rec)
