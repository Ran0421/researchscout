Evaluated on 12 queries with at least one relevant paper.

| system | ndcg@10 | p@5 | mrr | recall@20 | judged@10 |
|---|---|---|---|---|---|
| bm25 | 0.639 | 0.717 | 0.903 | 0.653 | 1.000 |
| dense | 0.580 | 0.717 | 0.808 | 0.609 | 1.000 |
| hybrid_rrf | 0.665 | 0.800 | 0.819 | 0.717 | 1.000 |
| hybrid_rrf+ce | 0.731 | 0.867 | 1.000 | 0.744 | 1.000 |

Paired bootstrap vs `bm25` on nDCG@10 (95% CI over queries):

| system | mean diff | 95% CI | p |
|---|---|---|---|
| dense | -0.059 | [-0.253, +0.128] | 0.559 |
| hybrid_rrf | +0.026 | [-0.081, +0.124] | 0.617 |
| hybrid_rrf+ce | +0.092 | [-0.007, +0.214] | 0.074 |
