"""
Clinical Trial RAG: a tool-calling agent, and a two-agent set-up to compare it with.

The agent in agent.py follows a fixed graph: retrieve, grade, rewrite, answer.
This one decides its own steps. The language model is given two tools and
chooses which to call, with what arguments, and when it has enough to answer.

    search_trials(query)   finds trials by words or meaning: up to 5 trials,
                           each with its NCT ID, its title and a short excerpt
    get_trial(nct_id)      one record by its ID: its title and the conditions
                           it lists, or a plain "not in the database"

Tool calling is native. The tools are described to the model inside the
request (the OpenAI "tools" format) and the model replies with a structured
call, a tool name and JSON arguments, instead of text. This code runs the
call, sends the result back, and asks again, until the model answers without
calling a tool or runs out of steps.

Two set-ups run on the same tasks (eval/05_tasks.py):

    single      one agent with both tools
    two_agent   the same agent as researcher, then a checker: a second agent
                with its own instructions and the get_trial tool only, which
                approves the answer or sends it back once with the problem

The two-agent set-up costs more model calls on every task. Whether it earns
them is measured, not assumed.

Used by the evaluation only. The app does not call this file.
"""
import json
import re

from src import rag

MAX_STEPS = 6            # model calls the researcher may spend on one task
CHECKER_STEPS = 4        # model calls the checker may spend
REVISE_STEPS = 3         # model calls the researcher may spend after being sent back
EXCERPT_CHARS = 240
TRIAL_ID = re.compile(r"^NCT\d{8}$")

SEARCH_TRIALS = {"type": "function", "function": {
    "name": "search_trials",
    "description": "Find clinical trials in the database by words or meaning. Returns up to 5 trials, "
                   "each with its NCT ID, its title and a short excerpt.",
    "parameters": {"type": "object", "properties": {
        "query": {"type": "string", "description": "What to look for: a title, a drug, a condition, a phrase."}},
        "required": ["query"]}}}

GET_TRIAL = {"type": "function", "function": {
    "name": "get_trial",
    "description": "Look up one trial record by its NCT ID. Returns its title and the conditions it lists, "
                   "or says that the ID is not in the database.",
    "parameters": {"type": "object", "properties": {
        "nct_id": {"type": "string", "description": "The trial's ID, like NCT01234567."}},
        "required": ["nct_id"]}}}

ANSWER_FORMAT = """Reply with one JSON object and nothing else:
{"nct_ids": [], "conditions": [], "not_found": false}
nct_ids: the trial IDs the task asks you to find or pick. Empty when it asks for none.
conditions: the conditions the task asks for, each copied exactly as the record lists it. Empty when it asks for none, or there are none.
not_found: true when a trial the task names by its ID is not in the database. Then leave both lists empty."""

RESEARCHER_PROMPT = f"""You answer tasks about a database of clinical trial records. You have two tools.
search_trials(query) finds trials by words or meaning.
get_trial(nct_id) returns one record: its title and the conditions it lists.

Work from the tools, never from memory. Copy IDs and conditions exactly as the tools return them.
When you have what the task asks for, stop calling tools and give your answer.

{ANSWER_FORMAT}"""

CHECKER_PROMPT = """You check another agent's answer to a task about a database of clinical trial records.
You are given the task, the tool results the first agent saw, and its answer.
You have one tool, get_trial(nct_id), to look at a record yourself when the results you were given do not settle it.

Check that the answer does what the task asks: every ID and every condition in it is right, none is missing,
conditions are copied exactly as the record lists them, and not_found is true only when a trial the task names
is not in the database.

Reply with one JSON object and nothing else:
{"verdict": "approve", "problem": ""}
verdict: "approve" when the answer is right, "revise" when it is not.
problem: what is wrong, in one sentence. Empty when you approve."""

FORMAT_REMINDER = "That was not the JSON object. " + ANSWER_FORMAT
OUT_OF_STEPS = "You are out of steps. Give your final answer now, from what you have. " + ANSWER_FORMAT
UNREADABLE_CALL = "Your last tool call could not be read. Call one tool with valid JSON arguments, or give your final answer."


class Toolbox:
    """The two tools, as plain functions over the trial records and a search function."""

    def __init__(self, trials, search, tracer=None):
        self.by_id = {t["nct_id"]: t for t in trials}
        self.search, self.tracer = search, tracer

    def search_trials(self, query):
        return json.dumps([{"nct_id": r["nct_id"], "title": r["title"], "excerpt": " ".join(r["text"].split())[:EXCERPT_CHARS]}
                           for r in self.search(query)], ensure_ascii=False)

    def get_trial(self, nct_id):
        key = nct_id.strip().upper()
        record = self.by_id.get(key)
        if record is None:
            return json.dumps({"nct_id": key, "found": False, "message": "No trial with this ID is in the database."})
        return json.dumps({"nct_id": key, "found": True, "title": record["title"], "conditions": record["conditions"]}, ensure_ascii=False)

    def call(self, name, arguments_text, allowed):
        """Run one tool call the model asked for. Returns (text for the model, whether the call was usable).
        A call that cannot be run is answered with a message that says why, so the model can try again."""
        if name not in allowed:
            return f"There is no tool named {name}. The tools are: {', '.join(sorted(allowed))}.", False
        try:
            arguments = json.loads(arguments_text or "{}")
        except ValueError:
            return "The arguments were not valid JSON. Send one JSON object.", False
        wanted = "query" if name == "search_trials" else "nct_id"
        value = arguments.get(wanted) if isinstance(arguments, dict) else None
        if not isinstance(value, str) or not value.strip():
            return f'{name} needs one argument: {{"{wanted}": "..."}}.', False
        if name == "get_trial" and not TRIAL_ID.match(value.strip().upper()):
            return "A trial ID is the letters NCT followed by 8 digits.", False
        if self.tracer is not None:
            with self.tracer.step(name, {wanted: value}, kind="TOOL") as holder:
                text = getattr(self, name)(value)
                holder["outputs"] = {"result": text}
                return text, True
        return getattr(self, name)(value), True


def _new_log():
    return {"model_calls": 0, "tool_calls": [], "tool_errors": 0, "unreadable_calls": 0, "hit_step_limit": False}


def run_loop(client, messages, tools, toolbox, max_steps, log):
    """Ask the model, run the tools it calls, and ask again, until it answers in text or the steps run out.
    `messages` grows as the conversation does. Returns the model's final text."""
    allowed = {t["function"]["name"] for t in tools}
    for _ in range(max_steps):
        log["model_calls"] += 1
        try:
            response = client.chat.completions.create(
                model=rag.LLM_MODEL, messages=messages, tools=tools, tool_choice="auto",
                temperature=0.0, max_tokens=1024, extra_body=rag.LLM_EXTRA_BODY)
        except Exception as error:
            # Some services reply 400 when the model writes a tool call they cannot read. Tell the model and go on.
            text = str(error)
            if getattr(error, "status_code", None) == 400 and ("tool_use_failed" in text or "failed_generation" in text or "Failed to call a function" in text):
                log["unreadable_calls"] += 1
                messages.append({"role": "user", "content": UNREADABLE_CALL})
                continue
            raise
        message = response.choices[0].message
        calls = getattr(message, "tool_calls", None) or []
        if not calls:
            return (message.content or "").strip()
        messages.append({"role": "assistant", "content": message.content or "", "tool_calls": [
            {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}} for c in calls]})
        for c in calls:
            text, usable = toolbox.call(c.function.name, c.function.arguments, allowed)
            log["tool_calls"].append({"name": c.function.name, "arguments": c.function.arguments, "usable": usable, "result": text})
            log["tool_errors"] += not usable
            messages.append({"role": "tool", "tool_call_id": c.id, "content": text})
    # Out of steps: one last call with the tools switched off, so the model has to answer.
    log["hit_step_limit"] = True
    log["model_calls"] += 1
    messages.append({"role": "user", "content": OUT_OF_STEPS})
    response = client.chat.completions.create(
        model=rag.LLM_MODEL, messages=messages, tools=tools, tool_choice="none",
        temperature=0.0, max_tokens=1024, extra_body=rag.LLM_EXTRA_BODY)
    return (response.choices[0].message.content or "").strip()


def _json_object(text):
    """The first complete JSON object in a reply, or None. A host can put a stray brace in front of the
    model's JSON (seen on Amazon Bedrock, November 25, 2026), so every opening brace is tried in turn."""
    decoder = json.JSONDecoder()
    for start, character in enumerate(text):
        if character == "{":
            try:
                obj, _ = decoder.raw_decode(text, start)
            except ValueError:
                continue
            if isinstance(obj, dict):
                return obj
    return None


def parse_answer(text):
    """The final answer as {"nct_ids", "conditions", "not_found"}, or None when the text is not that object."""
    obj = _json_object(text)
    if obj is None:
        return None
    for key in ("nct_ids", "conditions"):
        if not isinstance(obj.get(key), list) or not all(isinstance(v, str) for v in obj[key]):
            return None
    flag = obj.get("not_found")
    if isinstance(flag, str) and flag.strip().lower() in ("true", "false"):
        flag = flag.strip().lower() == "true"
    if not isinstance(flag, bool):
        return None
    return {"nct_ids": [x.strip().upper() for x in obj["nct_ids"]],
            "conditions": [x.strip() for x in obj["conditions"]], "not_found": flag}


def parse_check(text):
    """The checker's reply as {"verdict", "problem"}, or None when it cannot be read."""
    obj = _json_object(text)
    if obj is None or obj.get("verdict") not in ("approve", "revise"):
        return None
    return {"verdict": obj["verdict"], "problem": str(obj.get("problem", "")).strip()}


def solve(client, task, toolbox):
    """One agent, both tools. Returns its answer (or None), its final text, the conversation and a log."""
    log = _new_log()
    messages = [{"role": "system", "content": RESEARCHER_PROMPT}, {"role": "user", "content": task}]
    text = run_loop(client, messages, [SEARCH_TRIALS, GET_TRIAL], toolbox, MAX_STEPS, log)
    answer = parse_answer(text)
    log["format_repairs"] = 0
    if answer is None:                                  # one request to put the answer in the format
        log["format_repairs"] = 1
        messages += [{"role": "assistant", "content": text}, {"role": "user", "content": FORMAT_REMINDER}]
        text = run_loop(client, messages, [SEARCH_TRIALS, GET_TRIAL], toolbox, 2, log)
        answer = parse_answer(text)
    return {"answer": answer, "text": text, "messages": messages, "log": log}


def evidence(log):
    """The tool calls the researcher made and what came back, as text for the checker."""
    lines = [f'{c["name"]}({c["arguments"]}) returned: {c["result"]}' for c in log["tool_calls"]]
    return "\n".join(lines) or "It called no tools."


def check_and_revise(client, task, first, toolbox):
    """The second agent. It checks the researcher's answer and may send it back once.
    Returns the final answer with what the checker said and a log of the extra work."""
    log = _new_log()
    shown = json.dumps(first["answer"], ensure_ascii=False) if first["answer"] is not None else first["text"]
    messages = [{"role": "system", "content": CHECKER_PROMPT},
                {"role": "user", "content": f"Task: {task}\n\nTool results the first agent saw:\n{evidence(first['log'])}\n\nIts answer:\n{shown}"}]
    check = parse_check(run_loop(client, messages, [GET_TRIAL], toolbox, CHECKER_STEPS, log))
    out = {"answer": first["answer"], "verdict": check["verdict"] if check else "unreadable",
           "problem": check["problem"] if check else "", "revised": False, "log": log}
    if check is None or check["verdict"] == "approve":
        return out                                      # an unreadable check changes nothing: the first answer stands
    conversation = first["messages"] + [
        {"role": "assistant", "content": first["text"]},
        {"role": "user", "content": f"A checker looked at your answer and found a problem: {check['problem']} "
                                    "Use the tools again if you need to. Then reply with the corrected JSON object and nothing else."}]
    revised = parse_answer(run_loop(client, conversation, [SEARCH_TRIALS, GET_TRIAL], toolbox, REVISE_STEPS, log))
    if revised is not None:
        out["answer"], out["revised"] = revised, revised != first["answer"]
    return out
