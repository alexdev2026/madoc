"""Adapters that plug real (teammates') agents into the MADoc orchestrator.

``madoc_agents.team``        the worker and writer from "MADoc - Worker + Writer"
``madoc_agents.team_index``  builds a RepoIndex from their database
``madoc_agents.team_score``  scores run exports with their evaluation (runs in their env)

Nothing here is imported by ``madoc`` itself: the orchestrator stays stdlib-only.
"""
