"""SKELETON stand-ins for teammates' components, so the whole pipeline can be
run and tested before the real pieces arrive. Each one passes its conformance
kit (``madoc.testing.conformance``) and is wired in through a run spec, exactly
like the real implementation will be. Replace them; don't grow them.

    llm.py        minimal OpenAI-compatible chat client (LM Studio / llmster / vLLM)
    agents.py     worker / writer / reducer on top of the client
    store.py      persistent SQLite ArtifactStore (stands in for Qdrant)
    policies.py   MADoc-R policies: two deterministic heuristics + an LLM scheduler
    evaluate.py   toy evaluation over export directories (not the real metrics)
"""
