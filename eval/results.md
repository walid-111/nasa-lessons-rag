# Results

## Search (40 questions)

| Search | Hit@1 | Hit@5 | MRR@10 | Median time |
|---|---|---|---|---|
| dense | 62.5% | 85.0% | 0.724 | 41 ms |
| bm25 | 67.5% | 92.5% | 0.791 | 25 ms |
| hybrid | 75.0% | 95.0% | 0.831 | 32 ms |
| rerank | 90.0% | 97.5% | 0.931 | 827 ms |

## Refusal (min_score = -2.5)

- Questions with an answer that pass: 40 / 40
- Questions without an answer that are refused: 10 / 10

## Answers

- Model: qwen3:0.6b
- Answers that cite the right lesson: 37 / 40
- Answers that cite a source that does not exist: 0 / 40
- Wrong refusals: 0 / 40
- Median time for a full answer: 14.5 s
