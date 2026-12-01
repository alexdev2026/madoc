"""Seams between MADoc components that run as separate tools or processes.

* ``index_files``: versioned JSON files for the preprocessor's output
  (``index.json`` for the orchestrator, ``references.json`` for evaluation only).
* ``index_check``: contract checks on a ``RepoIndex`` (run them in the
  preprocessor's CI; the executor runs them before planning).
"""
