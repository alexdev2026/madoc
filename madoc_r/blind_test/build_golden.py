"""Build the golden dataset and the blind-test page from the 300-component sample.

The 40 components were picked by hand from the top of a ranking of the
ORIGINAL docstrings by the static checks (Google style, every parameter
documented, correct Returns/Raises, enough words). Weak summaries, boilerplate
and very large classes (200+ lines, too much to read in a test) were left out.

Outputs (all in this folder):
    golden_dataset.json  40 items: source, original docstring, MADoc docstring.
    answer_key.json      Which side (A or B) is MADoc for each item. Keep private.
    blind_test.html      The page raters open. It does not say which is which.

Run from the repository root:
    uv run python -m blind_test.build_golden
"""

import ast
import base64
import json
import random
import sqlite3
import textwrap
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
DATABASE = ROOT / "data" / "madoc.db"
REPOSITORIES = ROOT / "data" / "repositories"
MADOC_RUN = ROOT / "data" / "results" / "madoc_agent_gemma-4-e2b_sample" / "docstrings.jsonl"
SEED = 585

# One key per rater. Each opens a different 10 of the 40 items.
RATER_KEYS = ["amber-falcon-27", "cobalt-otter-58", "jade-heron-14", "ruby-lynx-93"]

GOLDEN = [
    "MetaGPT::metagpt/utils/s3.py::S3.get_object",
    "autogen::python/packages/autogen-ext/src/autogen_ext/tools/azure/_ai_search.py::BaseAzureAISearchTool._process_credential",
    "ChatDev::functions/function_calling/web.py::web_search",
    "MetaGPT::examples/di/InfiAgent-DABench/DABench.py::parse_prediction",
    "MetaGPT::metagpt/actions/rebuild_class_view.py::RebuildClassView._diff_path",
    "MetaGPT::metagpt/actions/requirement_analysis/trd/detect_interaction.py::DetectInteraction.run",
    "MetaGPT::metagpt/tools/libs/email_login.py::email_login_imap",
    "MetaGPT::metagpt/utils/common.py::remove_affix",
    "autogen::python/packages/autogen-studio/autogenstudio/eval/orchestrator.py::EvalOrchestrator.tabulate_results",
    "MetaGPT::metagpt/utils/common.py::check_http_endpoint",
    "MetaGPT::metagpt/actions/search_enhanced_qa.py::SearchEnhancedQA.run",
    "MetaGPT::metagpt/schema.py::Document.load",
    "MetaGPT::metagpt/strategy/base.py::ThoughtTree.update_node",
    "autogen::python/packages/autogen-agentchat/src/autogen_agentchat/base/_task.py::TaskRunner.run",
    "autogen::python/packages/autogen-core/src/autogen_core/models/_model_client.py::ChatCompletionClient.create_stream",
    "MetaGPT::metagpt/utils/text.py::split_paragraph",
    "ChatDev::runtime/node/executor/factory.py::NodeExecutorFactory.create_executors",
    "ChatDev::runtime/node/executor/base.py::NodeExecutor.execute",
    "autogen::python/packages/autogen-ext/src/autogen_ext/tools/mcp/_stdio.py::StdioMcpToolAdapter._from_config",
    "MetaGPT::metagpt/repo_parser.py::DotReturn.sort",
    "autogen::python/packages/autogen-agentchat/src/autogen_agentchat/teams/_group_chat/_graph/_digraph_group_chat.py::GraphFlowManager._build_lookup_tables",
    "autogen::python/packages/autogen-ext/src/autogen_ext/code_executors/azure/_azure_container_code_executor.py::ACADynamicSessionsCodeExecutor.execute_code_blocks",
    "autogen::python/packages/autogen-core/src/autogen_core/_agent_runtime.py::AgentRuntime.agent_save_state",
    "ChatDev::runtime/node/agent/providers/base.py::ModelProvider.call_model",
    "ChatDev::runtime/node/executor/loop_timer_executor.py::LoopTimerNodeExecutor",
    "autogen::python/packages/autogen-core/src/autogen_core/_routed_agent.py::message_handler",
    "autogen::python/packages/autogen-ext/src/autogen_ext/code_executors/local/__init__.py::LocalCommandLineCodeExecutor.stop",
    "MetaGPT::metagpt/utils/report.py::TerminalReporter",
    "MetaGPT::examples/di/InfiAgent-DABench/DABench.py::reformat",
    "autogen::python/packages/autogen-core/src/autogen_core/_queue.py::Queue.shutdown",
    "MetaGPT::metagpt/utils/report.py::GalleryReporter",
    "MetaGPT::metagpt/repo_parser.py::DotClassRelationship",
    "autogen::python/packages/autogen-core/src/autogen_core/_subscription.py::Subscription.id",
    "autogen::python/packages/autogen-core/src/autogen_core/_agent_id.py::AgentId.type",
    "MetaGPT::metagpt/actions/write_tutorial.py::WriteDirectory.run",
    "MetaGPT::metagpt/roles/searcher.py::Searcher",
    "MetaGPT::metagpt/actions/invoice_ocr.py::InvoiceOCR",
    "MetaGPT::metagpt/utils/custom_decoder.py::py_scanstring",
    "MetaGPT::metagpt/actions/extract_readme.py::ExtractReadMe",
    "autogen::python/packages/autogen-ext/src/autogen_ext/tools/mcp/_host/_elicitation.py::Elicitor",
]

DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def source_without_docstring(repository: str, path: str, start: int, end: int) -> str:
    """The component's original code (decorators included) minus its own docstring."""
    text = (REPOSITORIES / repository / path).read_text(encoding="utf-8")
    lines = text.splitlines()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)  # Bad escapes in some repo files.
        tree = ast.parse(text)
    node = next(
        item
        for item in ast.walk(tree)
        if isinstance(item, DEFINITIONS)
        and start in (item.lineno, *(d.lineno for d in item.decorator_list))
    )
    first = min([node.lineno, *(d.lineno for d in node.decorator_list)])
    body = node.body[0]
    drop = set()
    if (
        isinstance(body, ast.Expr)
        and isinstance(body.value, ast.Constant)
        and isinstance(body.value.value, str)
    ):
        drop = set(range(body.lineno, body.end_lineno + 1))
    kept = [lines[n - 1] for n in range(first, max(end, node.end_lineno) + 1) if n not in drop]
    return textwrap.dedent("\n".join(kept)).strip("\n")


def main() -> None:
    database = sqlite3.connect(DATABASE)
    madoc = {}
    for line in MADOC_RUN.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        madoc[row["component_id"]] = row
    assert len(GOLDEN) == 40 == len(set(GOLDEN))

    items = []
    for number, component_id in enumerate(GOLDEN, 1):
        row = madoc[component_id]
        assert row["original"] and row["generated"], component_id
        meta = json.loads(
            database.execute(
                "select metadata from components where component_id = ?", (component_id,)
            ).fetchone()[0]
        )
        repository, path, name = component_id.split("::")
        items.append({
            "item_id": f"G{number:02d}",
            "component_id": component_id,
            "repository": repository,
            "path": path,
            "name": name,
            "kind": row["kind"],
            "source": source_without_docstring(
                repository, path, meta["lines"]["original_start"], meta["lines"]["original_end"]
            ),
            "ground_truth": row["original"],
            "madoc": row["generated"],
        })

    rng = random.Random(SEED)
    # Spread repositories and kinds evenly: sort, then deal the items round-robin.
    order = sorted(items, key=lambda item: (item["repository"], item["kind"], rng.random()))
    raters = {key: [] for key in RATER_KEYS}
    for index, item in enumerate(order):
        raters[RATER_KEYS[index % len(RATER_KEYS)]].append(item)

    answer_key, page_data = {}, {}
    for key, rater_items in raters.items():
        # Exactly half of each rater's items show MADoc as A.
        madoc_sides = ["A"] * (len(rater_items) // 2) + ["B"] * (len(rater_items) - len(rater_items) // 2)
        rng.shuffle(madoc_sides)
        rng.shuffle(rater_items)
        shown = []
        for item, side in zip(rater_items, madoc_sides):
            item["rater_key"] = key
            answer_key[item["item_id"]] = {
                "component_id": item["component_id"],
                "rater_key": key,
                "madoc_side": side,
            }
            a, b = (item["madoc"], item["ground_truth"]) if side == "A" else (item["ground_truth"], item["madoc"])
            shown.append({
                "id": item["item_id"],
                "repo": item["repository"],
                "path": item["path"],
                "name": item["name"],
                "kind": item["kind"],
                "source": item["source"],
                "a": a,
                "b": b,
            })
        page_data[key] = base64.b64encode(json.dumps(shown).encode("utf-8")).decode("ascii")

    items.sort(key=lambda item: item["item_id"])
    (HERE / "golden_dataset.json").write_text(
        json.dumps({"madoc_run": "madoc_agent_gemma-4-e2b_sample", "items": items}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (HERE / "answer_key.json").write_text(json.dumps(answer_key, indent=2) + "\n", encoding="utf-8")
    template = (HERE / "template.html").read_text(encoding="utf-8")
    (HERE / "blind_test.html").write_text(
        template.replace("/*__DATA__*/{}", json.dumps(page_data)), encoding="utf-8"
    )
    for key, rater_items in raters.items():
        print(key, [item["item_id"] for item in rater_items])


if __name__ == "__main__":
    main()
