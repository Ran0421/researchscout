Quality-filter ablation on 12 labeled queries (raw corpus: 500 papers; cleaned: 461 papers).

| system | corpus | ndcg@10 | p@5 | mrr | recall@20 | judged@10 |
|---|---|---|---|---|---|---|
| bm25 | raw | 0.639 | 0.700 | 0.903 | 0.642 | 0.975 |
| bm25 | clean | 0.639 | 0.717 | 0.903 | 0.653 | 1.000 |
| dense | raw | 0.578 | 0.717 | 0.808 | 0.599 | 0.983 |
| dense | clean | 0.580 | 0.717 | 0.808 | 0.609 | 1.000 |
| hybrid_rrf | raw | 0.650 | 0.783 | 0.819 | 0.717 | 0.983 |
| hybrid_rrf | clean | 0.665 | 0.800 | 0.819 | 0.717 | 1.000 |
| hybrid_rrf+ce | raw | 0.703 | 0.800 | 1.000 | 0.739 | 0.967 |
| hybrid_rrf+ce | clean | 0.731 | 0.867 | 1.000 | 0.744 | 1.000 |

Paired bootstrap, clean minus raw, nDCG@10 (95% CI over queries):

| system | mean diff | 95% CI | p |
|---|---|---|---|
| bm25 | -0.000 | [-0.015, +0.013] | 0.995 |
| dense | +0.003 | [+0.000, +0.008] | 0.700 |
| hybrid_rrf | +0.015 | [+0.001, +0.034] | 0.000 |
| hybrid_rrf+ce | +0.028 | [+0.004, +0.063] | 0.014 |
