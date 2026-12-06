## Retrieval (40 questions)

| Mode | Hit@1 | Hit@6 | MRR | Gold-chunk recall@6 | Median latency (s) |
|---|---|---|---|---|---|
| dense | 0.88 | 0.90 | 0.88 | 0.57 | 0.05 |
| bm25 | 0.97 | 1.00 | 0.99 | 0.90 | 0.03 |
| hybrid | 0.90 | 1.00 | 0.93 | 0.75 | 0.05 |
| hybrid_graph | 0.90 | 0.97 | 0.92 | 0.72 | 0.07 |
| full | 1.00 | 1.00 | 1.00 | 0.93 | 6.16 |

## Answers (15 questions, judged by qwen3.5:9b)

| Mode | Correct | Faithful to cited sources | Cites sources | Median end-to-end latency (s) |
|---|---|---|---|---|
| full | 1.00 | 1.00 | 1.00 | 12.6 |
| dense | 0.80 | 1.00 | 1.00 | 7.2 |
