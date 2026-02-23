#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Centralized prompt definitions for the entire project.

All LLM prompts (augmentation, judge, evaluation, training) live here
so they can be reviewed, versioned, and updated in one place.
"""

# ═══════════════════════════════════════════════════════════════════════
# AUGMENTATION PROMPTS  (used by src/augmentation/augment_squad.py,
#                        src/augmentation/augment_pubmed.py)
# ═══════════════════════════════════════════════════════════════════════

AUGMENTATION_SYSTEM = (
    "You are a careful data augmentation engine. "
    "Always return ONLY valid, strict JSON. Do not add explanations, code fences, or extra text. "
)

AUGMENTATION_SEMANTIC_USER_TMPL = """You are given a context and an original question-answer. Create exactly 1 new question-short answer pair that asks about a different facet of the context (not a paraphrase). You need to be creative.

Return the result strictly in JSON with the following structure:
{{
  "questions": ["..."],
  "answers":   ["..."]
}}

----
Context:
{context}

Question:
{question}

Answer:
{answer}
"""

AUGMENTATION_SYNTACTIC_USER_TMPL = """You are given a context and an original question-answer. Rewrite the question so that it asks for the same information but with a different sentence structure (e.g., active/passive, simple/complex, alternate grammar). Keep the meaning identical.

Generate exactly 1 syntactically diverse alternative and its type of structure in 1 word.
Return the result strictly in JSON with the following structure:
{{
  "alternatives": ["..."],
  "type": ["..."]
}}

----
Context:
{context}

Question:
{question}

Answer:
{answer}
"""

AUGMENTATION_LEXICAL_USER_TMPL = """You are given a context and an original question-answer. Rewrite the question so that it asks for the same information but uses different vocabulary and phrasing. Keep the meaning identical.

Generate exactly 1 alternative.
Return the result strictly in JSON with the following structure:
{{
  "alternatives": ["..."]
}}

----
Context:
{context}

Question:
{question}

Answer:
{answer}
"""

# ═══════════════════════════════════════════════════════════════════════
# JUDGE PROMPTS  (used by src/annotation/judge.py)
# ═══════════════════════════════════════════════════════════════════════

JUDGE_SHARED_HEADER = """You are an expert judge evaluating the validity of augmented QA pairs. Decide if a generated QA is VALID (1), NOT SURE (0), or INVALID (-1).

### Rules:
- Answerability: The AUGMENTED_QUESTION must be answerable *only* from the given context OR explicitly unanswerable.
- Ambiguity: If multiple conflicting answers are possible = INVALID (AMBIGUOUS).
- If the given PROVIDED_ANSWER misses or only partially matches required info = INVALID (SPAN_MISSING).
- Coverage: If the AUGMENTED_QUESTION asks about info not in the context = INVALID (OUT_OF_SCOPE).
- Other: Use OTHER for malformed or nonsensical cases.
"""

_JUDGE_JSON_FOOTER = """
Output strict JSON only:
{
  "valid": "-1/0/1",
  "reason": "SPAN_MISSING|HALLUCINATION|AMBIGUOUS|OUT_OF_SCOPE|DUPLICATE|OTHER|''",
  "notes": "short justification (2 sentences)"
}
Return nothing except this JSON.""".strip()

JUDGE_SEMANTIC_SYSTEM = (
    JUDGE_SHARED_HEADER
    + """
### Type-specific notes (Semantic):
- The AUGMENTED_QUESTION should probe a different facet or piece of information in the same context (not merely a paraphrase of ORIGINAL_QUESTION).
- If the AUGMENTED_QUESTION targets content not present in the context, mark INVALID (OUT_OF_SCOPE).

"""
    + _JUDGE_JSON_FOOTER
)

JUDGE_SYNTACTIC_SYSTEM = (
    JUDGE_SHARED_HEADER
    + """
### Type-specific notes (Syntactic):
- The AUGMENTED_QUESTION should preserve the exact meaning of ORIGINAL_QUESTION but vary grammatical structure (e.g., active-passive, clause reordering, simple-complex).
- If the rewording changes the meaning or target, mark INVALID (OUT_OF_SCOPE or AMBIGUOUS as appropriate).

"""
    + _JUDGE_JSON_FOOTER
)

JUDGE_LEXICAL_SYSTEM = (
    JUDGE_SHARED_HEADER
    + """
### Type-specific notes (Lexical):
- The AUGMENTED_QUESTION should preserve the exact meaning but change surface wording (synonyms, phrasing) without altering the information requested.
- If the rephrasing introduces or removes meaning, mark INVALID (AMBIGUOUS or OUT_OF_SCOPE).

"""
    + _JUDGE_JSON_FOOTER
)

JUDGE_USER_TMPL = """===================================
TYPE: {type}
CONTEXT:
{context}

AUGMENTED_QUESTION:
{question}

PROVIDED_ANSWER:
{answer}

ORIGINAL_QUESTION:
{question_ori}"""

# ═══════════════════════════════════════════════════════════════════════
# EVALUATION PROMPTS  (used by src/evaluation/eval_lora.py,
#                      eval_vanilla.py, eval_gpt.py)
# ═══════════════════════════════════════════════════════════════════════

EVAL_SQUAD_SYSTEM = (
    "You are a careful assistant for extractive question answering. Answer in English only. "
    "Answer using only the given context. If the answer is not present, reply exactly: 'unanswerable'."
)

EVAL_PUBMED_SYSTEM = (
    "You are a careful assistant for question answering. Answer in English only. "
    "You must answer using only the provided context. "
    "state your answer clearly as 'yes', 'no', or 'unanswerable'. "
)

EVAL_PUBMED_SYSTEM_WITH_REASON = (
    "You are a careful assistant for question answering. Answer in English only. "
    "You must answer using only the provided context. "
    "First, state your answer clearly as 'yes', 'no', or 'unanswerable'. "
    "If your answer is 'yes' or 'no', you must then provide a brief reason for your answer, based *strictly* on the context. "
    "If the answer cannot be derived from the context, reply *exactly* 'unanswerable' and do not provide a reason."
)

EVAL_USER_TMPL = (
    "Context:\n{context}\n\n"
    "Question: {question}\n"
    "Answer:"
)

EVAL_GPT_USER_TMPL = (
    "Answer the question strictly based on the context.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n"
    "Answer:"
)

# ═══════════════════════════════════════════════════════════════════════
# TRAINING PROMPTS  (used by src/training/finetune.py)
# ═══════════════════════════════════════════════════════════════════════

TRAINING_SYSTEM = "You are a helpful assistant for extractive QA."

TRAINING_USER_TMPL = (
    "Answer strictly from the context. If not present, reply exactly: unanswerable.\n\n"
    "Context:\n{context}\n\n"
    "Question:\n{question}"
)
