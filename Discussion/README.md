# Discussion

Saad's notes stay here. Do not delete earlier thoughts.

## 22 Dec 2026

- Old repo was one assignment notebook. Demo ran on 3 PDFs. That looked small on the profile.
- Ask: make the project bigger and industry standard.
- Keep multimodal PDF scope: text, tables, images.
- Author on commits: Saad only.
- Sample corpus is 5 owned PDFs. Gold eval is 15 questions, including 2 refusals.
- Local measured BM25 run: Recall@5 1.000, answer contains 1.000, refusal 1.000, citation precision 0.628.

## 22 Dec 2026 — public NIST upgrade

- Dummy Northline PDFs are not portfolio sources. Use real NIST PDFs.
- Keep CLIP + MiniLM. Add rewrite, MMR, rare-token boost, captions, span-hit eval.
- Do not quote document Recall@5 1.000 as the product win. Span hit and answer contains are the honest scores.
- Last BM25 run: 3 NIST PDFs, 1,451 chunks, span hit@5 0.833, answer contains 0.611, refusal 1.000.

## 23 Dec 2026

- MiniLM, CLIP, and the cross-encoder were installed and measured.
- Hybrid run with all three lanes loaded: span hit 18 of 18, answer contains 14 of 18, citation precision 0.880, refusal 3 of 3.
- CLIP needed a transformers 5.x fix: `get_image_features` now returns a pooling object, not a raw tensor.

## 24 Dec 2026

- Ask: add a portfolio demo surface, not a new retrieval stack.
- Kept BM25 + MiniLM + CLIP + RRF + rerank + citations + refusal.
- Added a local ask page on port 8088. Same `/ask` contract. Out-of-corpus questions still refuse.
- Set aside ColPali, hosted vector DBs, and LLM-as-judge.
- Ask page restyled as a paper research desk: serif title, citation rail, lime Ask. Same retrieve path.
