"""dopt: solver-in-hand design optimization (spec_v1, frozen 2026-12-02).

env.py          DesignEnv interface and value types (spec §3)
parse.py        reply / action parsing
episode.py      design tree, call ledger, the single step path, from_log (§4)
context.py      prompt builder (§4)
llm.py          OpenAI-compatible actor (vLLM, Qwen3.8-27B thinking)
archive.py      exact-match archive answers
score.py        q_j, S at 20 and B, aggregation (§5)
replay.py       replay verifier
comparators.py  gates and references (§6)
families/       DesignEnv implementations (toy_truss2d for development)
cli.py          make-problems / run / llm / verify / score
"""
