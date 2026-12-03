"""Does the writer model see their system prompt? Sends one of their baseline
requests twice: as their code sends it (system + user message), and with the
instructions moved into the user message. Compares the prompt tokens the server
reports, and whether each reply is a usable docstring (their read_response).

    . scripts/team/env.sh && .venv-team/bin/python scripts/team/check_system_prompt.py
"""
import sys
sys.path.insert(0, "work/team")
from madoc_agents.team import runtime
from writer.messages import create_messages
from writer.prompt import SYSTEM_PROMPT
from writer.response import read_response
from llm.client import ModelSettings
from llm.models import Role, count_message_tokens

rt = runtime(database="work/team.db", calls_log=None)
prof = rt.profiles[Role.WRITER]
for cid in ["itsdangerous::src/itsdangerous/exc.py::BadData",
            "itsdangerous::src/itsdangerous/exc.py::BadSignature.__init__"]:
    _, meta = rt.file(cid.rpartition("::")[0])
    comp = next(c for c in meta.components if c.component_id == cid)
    msgs = create_messages(SYSTEM_PROMPT, comp, rt.db().get_component_source(cid))
    merged = [{"role": "user", "content": msgs[0]["content"] + "\n\n" + msgs[1]["content"]}]
    print("=====", cid.rsplit("::", 1)[1])
    for name, m in [("A: as their code sends it (system + user)", msgs), ("B: instructions inside the user message", merged)]:
        r = rt.caller.client.generate(m, ModelSettings(model=prof.identifier))
        doc, err = read_response(r.text, r.finish_reason)
        print(f"-- {name}: expected ~{count_message_tokens(prof, m)} tokens, server read {r.input_tokens}; "
              f"{'USABLE' if doc else 'REJECTED: ' + str(err)}")
        print("   " + repr(r.text[:300]))
