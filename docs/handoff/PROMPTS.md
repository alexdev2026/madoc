# Handoff prompts

## Prompt 1: understanding session (a regular Claude chat; attach `01_understanding_madoc_d.md`)

```
I'm attaching a document that explains MADoc-D, the deterministic orchestrator I
built for my class project (multi-agent docstring generation). I need to understand
it deeply enough to design a poster, give a presentation, answer questions, and
decide on next steps and evaluation. Treat the document as the source of truth: use
its exact data and traces, and if something is ambiguous or missing, ask me
instead of inventing details.

Work through these one at a time, checking in with me after each:

1. Explain the algorithm back to me in 5-7 steps, at the level of a class
   presentation. After each step, ask me one question to check my understanding.

2. Build an interactive visualisation that steps through a run on the "demo"
   repository using the exact data in sections 3-5:
   - planning: groups, task DAG, priorities;
   - the execution loop one step at a time: the READY set, the task chosen, state
     changes, and the context each task receives (tiers and token counts from 5.5);
   - a control to make worker:utils.py fail and switch between the degrade, block
     and stop policies, matching the table in 4.4;
   - a second view showing the itsdangerous concurrency timeline from 4.2
     (critical-path workers versus writers filling the slots).

3. Help me design a research poster. Propose a layout (sections, which 3-4
   diagrams from section 11, and the key numbers from section 8, with their
   caveats), then draft the text for each panel.

4. Draft a 10-minute presentation outline (slide by slide, with speaker notes).

5. Quiz me. Ask the hardest questions a TA or classmate might ask about this
   design (correctness, determinism, robustness, fairness of the baseline
   comparison, limitations). Wait for my answer each time, then grade it and give
   a better answer.

6. Propose evaluation experiments and next steps, ranked by value versus effort.
   Say what each one would show, and what result would surprise us.
```

## Prompt 2: integration session (Claude Code in `/Users/alexdev/Desktop/MaDoc/madoc-orchestrator`)

```
My teammates' worker and writer agents are ready: <WHERE THEY ARE: path, repo URL
or package name, plus any notes they sent>.

Read CLAUDE.md, then docs/handoff/02_integration_session.md (the state of play and
the integration plan), then docs/integration.md and docs/review_notes.md. Run
`pytest -q` to confirm the baseline (235 passed expected).

Then follow the integration plan in section 4 of the handoff, step by step:

- Before running or changing anything, read the teammates' code fully. Report how
  their interfaces compare with the agent contracts (any mismatches, error
  handling, usage reporting, thread safety, the shape of their worker's per-
  component data), and propose an adapter if one is needed. Wait for my OK before
  writing it.
- Never modify the protected files listed in CLAUDE.md, and never change the
  shared contracts to fit their code. Raise contract issues with me instead.
- Ask me before restarting or reconfiguring Ollama (it's my machine). Remember
  Ollama's 4,096-token context truncates silently, so budgets must fit it.
- Use the conformance kits and the mock server first, then Ollama on the
  17-component subset, then full itsdangerous for all three modes. Use dry runs
  to check budgets before any real run. Run long jobs in the background.
- Commit after each green step with clear messages.

Finish with a summary covering: what plugged in cleanly, what needed adapters,
the budget settings, a run results table (completion, tokens, time, context
limits, retries) compared with the earlier skeleton runs in examples/runs/, any
new findings for docs/review_notes.md, and the questions I should take back to my
teammates.
```
