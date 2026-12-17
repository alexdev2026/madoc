# Blind test: MADoc vs. strong original docstrings

The test compares MADoc's docstrings with the original, human-written ones on 40 components. Two kinds of judge were used:

1. **Human blind test**: 4 team members, 10 different items each.
2. **LLM judge**: a fresh Claude subagent, also blind, judging all 40 items.

## Summary

| Judge | Items | MADoc preferred | Original preferred | MADoc share | Sign test p |
| --- | --- | --- | --- | --- | --- |
| Human raters (4 × 10) | 40 | 27 | 13 | 67.5% | **0.038** |
| LLM judge (completeness + correctness) | 40 | 19 | 21 | 47.5% | 0.875 |

- **Humans preferred MADoc** in two out of three comparisons. This is significant at the 5% level, and the originals were picked because they were strong.
- **The LLM judge found the two sources level.** It rated only completeness and correctness. Where it was confident (high or medium), it preferred the original in 17 of 27 items. Most of MADoc's wins came from low-confidence near-ties.
- **The two judges agree on only 18 of 40 items** (Cohen's κ = −0.08), which is no better than chance. Most disagreements come from 15 items: the humans preferred MADoc, but the LLM judge found a false claim or broken formatting in MADoc's docstring.

## Setup

### Golden dataset

- **Where the 40 items come from.** They were chosen from the 300-component evaluation sample (`experiments/sample_components.json`). The aim was to have the **strongest original docstrings**.
- **How they were chosen.** First, all 299 originals that have a MADoc docstring were ranked with the project's static checks:
  - Google style
  - every parameter documented
  - correct Returns/Raises
  - enough words

  Then the top of that list was reviewed by hand. These were left out:
  - weak summaries, such as "Initialize self." or "Implementation of `Action`'s `run` method"
  - copy-paste boilerplate
  - classes of 200 lines or more, which are too long to read during a test
- **What the set covers.**
  - 21 MetaGPT, 14 autogen and 5 ChatDev components.
  - By kind: 23 methods, 9 functions and 8 classes.
  - No code2flow or MemGPT items made the cut, because their originals are `:param:` style or thin.
- **The MADoc side.** It comes from run `madoc_agent_gemma-4-e2b_sample`:
  - Orchestrator: Qwen3.5-4B agent.
  - Workers: Gemma 4 E4B.
  - Writer: Gemma 4 E2B with the `guided` prompt.
- **Files.** The data is in `blind_test/golden_dataset.json`, and `blind_test/build_golden.py` rebuilds it.

### Human blind test

- **The page.** `blind_test/blind_test.html` is a single page with no dependencies. Each rater opened it with an access key that unlocked 10 items. The four sets do not overlap, so all 40 items were rated once.
- **What raters saw.** For each item:
  - the component's source code, with its own docstring removed
  - Docstring A and Docstring B
  - the component's name, kind, repository and file path

  Nothing on the page said which docstring was which.
- **Order and sides.** For each rater, MADoc was side A on exactly 5 items and side B on the other 5. Both the sides and the order of the items were random.
- **Instructions.** "Judge accuracy first (does it describe what the code really does?), then completeness and clarity." Raters had to pick one docstring, with no ties. Comments were optional.
- **The raters.** AQ, Alex, Gautham and Mythri. None had seen MADoc's output before the test, apart from Gautham, who had not looked at it for a long time.
- **Scoring.** Choices were matched to `blind_test/answer_key.json` by `blind_test/score_blind_test.py`.

### LLM judge

- **The judge.** A fresh general-purpose Claude subagent, with no context from the project or this work.
- **Its input.** It read one file holding the 40 items. Each item had the source (docstring removed), Docstring A and Docstring B. This copy was blinded again with a new random seed: MADoc was side A on 20 items and side B on 20. Repository names were removed.
- **What it was told.** It was told only that the two docstrings come from "different sources in random order". It was never told that one is generated. It could not read any other file, run code or use the web.
- **Criteria.** Exactly two, weighed together:
  - **Completeness**: purpose, parameters, return value, exceptions and important behaviour.
  - **Correctness**: claims must match the source, and wrong or unsupported claims count against a docstring.
- **Output.** A choice (A or B, no ties) for every item, with a confidence (high, medium or low) and a one-sentence reason. The results are in `blind_test/llm_judge_subagent_results.json`.
- **Side bias.** None. It picked A 19 times and B 21 times. It picked A on 9 of the 20 items where MADoc was A, and on 10 of the 20 where MADoc was B.

## Human results

### By rater

| Rater | Items | MADoc preferred | Original preferred | MADoc share | Sign test p | Median time per item | Total time |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AQ | 10 | 5 | 5 | 50% | 1.000 | 81 s | 14.7 min |
| Alex | 10 | 8 | 2 | 80% | 0.109 | 125 s | 25.0 min |
| Gautham | 10 | 9 | 1 | 90% | 0.021 | 41 s | 6.6 min |
| Mythri | 10 | 5 | 5 | 50% | 1.000 | 182 s | 62.3 min |
| **All** | **40** | **27** | **13** | **67.5%** | **0.038** | 81 s | 108.6 min |

Each rater judged different items, so a rater's share mixes personal preference with how hard their items were. Side A was chosen 17 times out of 40, so the raters showed no position bias.

### By repository and kind

| Group | Items | MADoc preferred | MADoc share | Sign test p |
| --- | --- | --- | --- | --- |
| autogen | 14 | 11 | 78.6% | 0.057 |
| ChatDev | 5 | 4 | 80.0% | 0.375 |
| MetaGPT | 21 | 12 | 57.1% | 0.664 |
| Classes | 8 | 7 | 87.5% | 0.070 |
| Methods | 23 | 16 | 69.6% | 0.093 |
| Functions | 9 | 4 | 44.4% | 1.000 |

None of these groups is significant on its own. MADoc did best on classes and on autogen. Functions were evenly split.

### What raters wrote

Comments explain 10 of the 40 choices:
- **Reasons MADoc won:**
  - The original was missing parts: "missing returns and exceptions" (`InvoiceOCR`).
  - The original was unusable: "not a useable docstring, providing no useful information about the class" (`GalleryReporter`).
  - The original guessed: "Usually this is a UUID … an assumption" (`Subscription.id`).
  - MADoc was simpler and more descriptive than a list of variable names (`_build_lookup_tables`).
- **Reasons the original won:**
  - MADoc made factual errors that the raters checked against the code. In `web_search`, it says `JSONDecodeError` is raised, but the code catches it. In `message_handler`, its claim about `func=None` is wrong.
  - Small points of precision (`S3.get_object`), and a stated rule the rater found useful for debugging (`AgentId.type`).

## LLM judge results

### Overall and by confidence

| Confidence | Items | MADoc preferred | Original preferred | Agrees with humans |
| --- | --- | --- | --- | --- |
| High | 7 | 3 | 4 | 5 |
| Medium | 20 | 7 | 13 | 8 |
| Low | 13 | 9 | 4 | 5 |
| **All** | **40** | **19** | **21** | **18** |

On the 27 items the judge was confident about, MADoc won 10 (37%, p = 0.25). Most low-confidence items were near-ties where both docstrings were correct, for example `S3.get_object`, `check_http_endpoint`, `_from_config` and `reformat`.

### By repository and kind

| Group | Items | MADoc preferred | MADoc share | Sign test p |
| --- | --- | --- | --- | --- |
| autogen | 14 | 5 | 35.7% | 0.424 |
| ChatDev | 5 | 2 | 40.0% | 1.000 |
| MetaGPT | 21 | 12 | 57.1% | 0.664 |
| Classes | 8 | 2 | 25.0% | 0.289 |
| Methods | 23 | 13 | 56.5% | 0.678 |
| Functions | 9 | 4 | 44.4% | 1.000 |

### Why the judge chose one docstring over the other

1. **A false claim in the other docstring.** This decided the most items, and it cut both ways:
   - MADoc lost for these false claims:
     - `web_search`: says an exception is raised that the code catches.
     - `Queue.shutdown`: says futures are "cancelled", but they are resolved.
     - `WriteDirectory.run`: says `*args`/`**kwargs` are passed to the LLM, but they are unused.
     - `ExtractReadMe`: invents a `NotImplementedError`.
     - `split_paragraph`: gives the wrong default separator.
     - `DotClassRelationship`: lists relationship values the code does not show.
     - `message_handler`: makes a wrong claim about `func=None`.
     - `_process_credential`: claims a `ValueError` for cases that raise `TypeError`.
   - The original lost for these false claims:
     - `email_login_imap`: says it returns `None` on a failed login.
     - `execute_code_blocks`: documents a nonexistent `input_files` parameter.
     - `InvoiceOCR`: invents a `language` parameter and gives a wrong default name.
     - `update_node`: says it "updates the tree", but it only creates new nodes.
2. **More complete coverage.**
   - MADoc won when it documented things the original left out:
     - retry behaviour and `RetryError` (`DetectInteraction.run`)
     - the missing `timeline` parameter (`call_model`)
     - the decode errors raised (`py_scanstring`)
     - the role of `project_path` (`Document.load`)
   - The original won when it documented more:
     - both operating modes (`LoopTimerNodeExecutor`)
     - full parameter options (`create_stream`)
     - return semantics (`NodeExecutor.execute`)
3. **Worked examples.** The originals of `_diff_path` and `remove_affix` include correct examples that show what each value or mode means.
4. **Malformed or filler output.** MADoc lost on these:
   - `TerminalReporter`, `GalleryReporter` and `Elicitor` start with a `class X` line, include an embedded `"""` block and end with `pass`.
   - `Subscription.id`, `agent_save_state` and `Elicitor` contain filler such as "Args: None", "Returns: None", a repeated signature, or "Raises: not documented".
5. **Unsupported claims count against a docstring, even when plausible.** This decided `AgentId.type` for MADoc, because the original's character rules are not visible in the source. It also decided `TaskRunner.run` for MADoc, because the original's statefulness claims are not shown in the abstract stub.

## How the two judges compare

| | LLM: MADoc | LLM: original | Total |
| --- | --- | --- | --- |
| **Humans: MADoc** | 12 | 15 | 27 |
| **Humans: original** | 7 | 6 | 13 |
| **Total** | 19 | 21 | 40 |

- **Agreement:** the two judges agree on 18 of 40 items (45%, Cohen's κ = −0.08). By rater, they agree on 3 of AQ's 10 items, 4 of Alex's, 5 of Gautham's and 6 of Mythri's.
- **Both prefer MADoc (12 items):** `parse_prediction`, `DetectInteraction.run`, `email_login_imap`, `tabulate_results`, `SearchEnhancedQA.run`, `TaskRunner.run`, `create_executors`, `execute_code_blocks`, `call_model`, `Searcher`, `InvoiceOCR`, `py_scanstring`. In these, MADoc describes more of what the code does and stays correct, or the original contains an error.
- **Both prefer the original (6 items):** `web_search`, `_diff_path`, `remove_affix`, `check_http_endpoint`, `message_handler`, `TerminalReporter`. These are a confirmed false claim (`web_search`, `message_handler`), originals with worked examples, a near-tie, and one malformed MADoc output.
- **Humans prefer MADoc, the LLM prefers the original (15 items):** this is the main disagreement. In 11 of these, the LLM judge's reason was a defect in MADoc's docstring:
  - **A false or unsupported claim:** `_process_credential`, `split_paragraph`, `Queue.shutdown`, `DotClassRelationship`, `WriteDirectory.run`, `ExtractReadMe`.
  - **Malformed or filler output:** `GalleryReporter`, `Elicitor`, `agent_save_state`, `Subscription.id`.
  - **Missing a behaviour:** `LoopTimerNodeExecutor` (standard mode returns an empty list).

  The humans chose MADoc on all of them. This suggests they rewarded MADoc's extra sections and detail without checking every claim against the code. On `GalleryReporter`, the rater named the original as the unusable one, while the LLM judge named MADoc's malformed output as the problem.
- **Humans prefer the original, the LLM prefers MADoc (7 items):** `S3.get_object`, `Document.load`, `update_node`, `_from_config`, `DotReturn.sort`, `reformat`, `AgentId.type`. Four of these are low-confidence near-ties for the LLM judge.

## Conclusions

1. **People who read the code prefer MADoc's docstrings over strong human-written ones** (67.5%, p = 0.038). The preference is strongest for classes and for the autogen components.
2. **On completeness and correctness alone, MADoc is level with these originals** (47.5%, p = 0.88). It wins where it covers behaviour the original leaves out. It loses where it states things the code does not support.
3. **The gap between the judges points to two fixable weaknesses:**
   - **Hallucinated details**, mostly in the Raises sections and in how arguments are used.
   - **Leftover formatting**: `class X` lines, `"""`/`pass`, repeated signatures and "None" filler sections.

   The LLM judge flagged 14 of the 40 MADoc docstrings: 8 with a false or unsupported claim, and 6 with malformed or filler output. A post-processing step that strips the formatting leftovers would remove several of them. The hallucinations need changes to the writer prompt or the retry checks.

## Limitations

- **The sample is small.** There are 40 items, and each human rated a different 10, so rater and item effects cannot be separated. None of the repository or kind groups is significant on its own.
- **Each item was rated by one human.** There is no agreement figure between human raters.
- **The LLM judge is a single model with one run.** It received a shorter list of criteria than the humans' instructions.
- **The golden set favours the originals on purpose.** Choosing originals that already pass the static checks means they are complete and Google-style. Against typical originals, MADoc would likely do better.
- **Both judges saw only the component's own source**, not the rest of its file or its dependencies. Some claims in either docstring may be true but impossible to check from that excerpt (for example `AgentId.type` and the `web_search` value lists).

## Per-item results

The reason column summarizes the LLM judge's one-line reason, rewritten to name MADoc or the original instead of A or B.

| Item | Component | Repository | Kind | Human rater | Human choice | LLM choice | LLM confidence | LLM reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G01 | S3.get_object | MetaGPT | method | Alex | Original | MADoc | low | Both accurate and complete; MADoc marginally more precise about the object key. |
| G02 | BaseAzureAISearchTool._process_credential | autogen | method | Gautham | MADoc | Original | medium | Original notes the dict conversion; MADoc claims `ValueError` for cases that raise `TypeError`. |
| G03 | web_search | ChatDev | function | AQ | Original | Original | medium | MADoc says `JSONDecodeError` is raised; the code catches it and returns the raw text. |
| G04 | parse_prediction | MetaGPT | function | Mythri | MADoc | MADoc | low | MADoc describes the parsing steps and the `@metric[value]` format more concretely. |
| G05 | RebuildClassView._diff_path | MetaGPT | method | AQ | Original | Original | high | Original explains `+`/`-`/`=` with correct examples; MADoc is vague. |
| G06 | DetectInteraction.run | MetaGPT | method | Mythri | MADoc | MADoc | medium | MADoc covers the LLM prompt, retries and `RetryError`; original omits them. |
| G07 | email_login_imap | MetaGPT | function | Gautham | MADoc | MADoc | high | Original falsely says `None` is returned on a failed login; MADoc documents the `AssertionError`. |
| G08 | remove_affix | MetaGPT | function | AQ | Original | Original | medium | Original explains each mode with correct examples; MADoc is generic. |
| G09 | EvalOrchestrator.tabulate_results | autogen | method | Alex | MADoc | MADoc | medium | MADoc describes the parallel fetch, sorted dimensions and `RunEntry` output; original is vaguer. |
| G10 | check_http_endpoint | MetaGPT | function | Mythri | Original | Original | low | Equivalent and correct; original's typed arguments are slightly clearer. |
| G11 | SearchEnhancedQA.run | MetaGPT | method | Gautham | MADoc | MADoc | low | MADoc describes the full pipeline (validate, rewrite, build context, answer). |
| G12 | Document.load | MetaGPT | method | Gautham | Original | MADoc | medium | MADoc explains how `project_path` sets the root path; original does not. |
| G13 | ThoughtTree.update_node | MetaGPT | method | AQ | Original | MADoc | medium | MADoc says it creates new nodes with their parent set; original wrongly says it updates the tree. |
| G14 | TaskRunner.run | autogen | method | Gautham | MADoc | MADoc | low | MADoc documents the `TaskResult` return; original's statefulness claims are not visible in the stub. |
| G15 | ChatCompletionClient.create_stream | autogen | method | AQ | MADoc | Original | medium | Original documents every parameter's options in more depth. |
| G16 | split_paragraph | MetaGPT | function | Gautham | MADoc | Original | low | MADoc gives a wrong `sep` default (`"."` instead of `".,"`). |
| G17 | NodeExecutorFactory.create_executors | ChatDev | method | Mythri | MADoc | MADoc | medium | MADoc covers the `subgraphs` default and the returned mapping. |
| G18 | NodeExecutor.execute | ChatDev | method | Gautham | MADoc | Original | low | Original explains that an empty list suppresses propagation. |
| G19 | StdioMcpToolAdapter._from_config | autogen | method | Mythri | Original | MADoc | low | MADoc notes that the config supplies the server parameters and the tool. |
| G20 | DotReturn.sort | MetaGPT | method | Mythri | Original | MADoc | low | MADoc states it sorts in place and returns the list; original is vaguer. |
| G21 | GraphFlowManager._build_lookup_tables | autogen | method | Alex | MADoc | Original | medium | Original names both tables, the grouping by target, and the graph argument. |
| G22 | ACADynamicSessionsCodeExecutor.execute_code_blocks | autogen | method | Gautham | MADoc | MADoc | high | Original documents a nonexistent `input_files` parameter; MADoc describes the setup steps correctly. |
| G23 | AgentRuntime.agent_save_state | autogen | method | Mythri | MADoc | Original | low | Original is clean and informative; MADoc has a stray signature line. |
| G24 | ModelProvider.call_model | ChatDev | method | Alex | MADoc | MADoc | medium | Original omits the `timeline` parameter; MADoc documents all of them. |
| G25 | LoopTimerNodeExecutor | ChatDev | class | Gautham | MADoc | Original | high | Original describes both modes; MADoc omits that standard mode returns an empty list. |
| G26 | message_handler | autogen | function | Mythri | Original | Original | medium | Original gives accurate usage rules; MADoc's claim about `func=None` is misleading. |
| G27 | LocalCommandLineCodeExecutor.stop | autogen | method | AQ | MADoc | Original | medium | Original covers both the temp-dir cleanup and the reset of the started state. |
| G28 | TerminalReporter | MetaGPT | class | Mythri | Original | Original | high | MADoc is malformed and invents a `str` return and `requests.HTTPError`. |
| G29 | reformat | MetaGPT | function | AQ | Original | MADoc | low | Both correct; MADoc describes the prompt more precisely, and the original has an unverifiable URL. |
| G30 | Queue.shutdown | autogen | method | AQ | MADoc | Original | high | Original explains the shutdown semantics; MADoc wrongly says pending futures are cancelled. |
| G31 | GalleryReporter | MetaGPT | class | AQ | MADoc | Original | medium | MADoc is malformed boilerplate; original explains the image-path and meta reporting. |
| G32 | DotClassRelationship | MetaGPT | class | Alex | MADoc | Original | medium | Original documents the attributes correctly; MADoc asserts unsupported relationship values. |
| G33 | Subscription.id | autogen | method | Mythri | MADoc | Original | medium | Original adds useful guidance for implementers; MADoc has filler `Args`. |
| G34 | AgentId.type | autogen | method | Alex | Original | MADoc | low | MADoc matches the simple getter; the original's character rules are not in the source. |
| G35 | WriteDirectory.run | MetaGPT | method | Alex | MADoc | Original | medium | MADoc wrongly says extra arguments reach the LLM and invents an exception. |
| G36 | Searcher | MetaGPT | class | Gautham | MADoc | MADoc | low | MADoc gives the defaults and the purpose, despite filler Returns/Raises sections. |
| G37 | InvoiceOCR | MetaGPT | class | Alex | MADoc | MADoc | high | Original invents a `language` parameter and a wrong default name. |
| G38 | py_scanstring | MetaGPT | function | Alex | MADoc | MADoc | medium | MADoc documents the `JSONDecodeError` cases that the original omits. |
| G39 | ExtractReadMe | MetaGPT | class | AQ | MADoc | Original | medium | MADoc invents a `NotImplementedError` and labels the attributes as `Args`. |
| G40 | Elicitor | autogen | class | Alex | MADoc | Original | medium | Original explains the purpose; MADoc has a stray header and empty Args/Returns/Raises filler. |

## Reproducing

```bash
uv run python -m blind_test.build_golden          # golden set, answer key, blind_test.html
python -m blind_test.score_blind_test <csv folder> # human results
```

The raters' CSV files are not stored in the repository. The scored human results are in `blind_test/blind_test_results.csv`, and the LLM judge's verdicts are in `blind_test/llm_judge_subagent_results.json`.
