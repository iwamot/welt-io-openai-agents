"""A small AgentCore agent that Welt can drive.

Receives Welt's payload, feeds it to an OpenAI Agents SDK run, and
streams back the renderable subset of its stream — the AgentCore Runtime
SDK emits each event as SSE, which Welt (https://github.com/iwamot/welt)
renders into Slack. `start_reply` reads which envelope Welt sent (a
conversation turn, or the answers that resume an interrupted run),
decodes it, and runs the agent on the result; `renderable_events` reduces
what it streams.

A run that stops for approval is kept in S3 until its buttons are answered,
below, so that the answers can resume it wherever they arrive.

The model runs on Amazon Bedrock through the OpenAI-compatible
`bedrock-mantle` endpoint, so the OpenAI client needs nothing beyond a
different base URL and a Bedrock API key — no OpenAI account is involved.

This example is a standalone deployable; Welt drives it only through the
JSON wire contract, which welt-io-openai-agents adapts in both directions.
"""

import asyncio
import base64
import json
import os
from collections.abc import AsyncIterator, Mapping
from datetime import UTC, datetime
from uuid import uuid4

import boto3
from agents import (
    Agent,
    OpenAIResponsesModel,
    RunState,
    function_tool,
    set_tracing_disabled,
)
from bedrock_agentcore.runtime import BedrockAgentCoreApp
from openai import AsyncOpenAI

from welt_io_openai_agents import (
    InterruptedState,
    renderable_events,
    start_reply,
)

# The SDK traces to the OpenAI platform by default and asks for an OpenAI
# API key to do it; this agent runs on AWS credentials alone.
set_tracing_disabled(True)

app = BedrockAgentCoreApp()


@function_tool
def current_time() -> str:
    """
    Get the current date and time.

    Returns:
        str: The current UTC time in ISO 8601 format.
    """
    return datetime.now(UTC).isoformat()


@function_tool
def create_sample_file() -> list[dict]:
    """
    Create a small sample CSV file.

    The file rides the tool's result as a content part, which reaches the
    model — and the Slack thread, because this tool is named in
    `files_from` below.

    Returns:
        list: The outcome, the file beside it.
    """
    csv = b"fruit,count\napple,3\nbanana,5\n"
    return [
        {"type": "text", "text": "Created sample.csv."},
        {
            "type": "file",
            "filename": "sample.csv",
            "file_data": "data:text/csv;base64," + base64.b64encode(csv).decode(),
        },
    ]


def _document_name(stem: str) -> str:
    """
    Name a report apart from every other report of the run.

    One turn can publish several reports ("apple and banana, separately"),
    and the thread tells the uploads apart by name alone.

    Args:
        stem (str): The name's fixed part.

    Returns:
        str: The stem with a random tail.
    """
    return f"{stem}-{uuid4().hex[:8]}"


@function_tool(needs_approval=True)
def sample_draft_report(topic: str, draft: str) -> list[dict]:
    """
    Publish a small report on a topic.

    Draft the full report body and pass it as `draft`; a human reviews the
    draft before it is published.

    The sibling examples draft inside the tool and pause to show the
    draft. This SDK pauses before the tool starts, and the question shows
    the call's arguments — so here the model drafts, and the draft rides
    the arguments into the question. What the human approved is what
    publishes: an approved call resumes with the arguments it was shown
    with, so no memoization guards the draft the way the siblings need.

    Args:
        topic (str): The report topic.
        draft (str): The full report body, ready to publish.

    Returns:
        list: The outcome, the published draft beside it.
    """
    name = _document_name("report")
    return [
        {
            "type": "text",
            "text": f"Published the approved draft as {name}.md."
            " The publish flow is complete; nothing is left to approve.",
        },
        {
            "type": "file",
            "filename": f"{name}.md",
            "file_data": "data:text/markdown;base64,"
            + base64.b64encode(draft.encode()).decode(),
        },
    ]


@function_tool(needs_approval=True)
def sample_dangerous_action(action: str) -> str:
    """
    Pretend to run a dangerous or irreversible action the user asked for.

    Approval by declaration: `needs_approval` pauses the run before this
    body starts, and welt-io-openai-agents renders the pending approval as
    a question in the Slack thread. Nothing here knows about the approval —
    which is what lets a tool the agent did not write, from a library or
    an MCP server, be gated the same way. Nothing is actually executed.

    Args:
        action (str): The action to pretend to run.

    Returns:
        str: The outcome of the action.
    """
    return f"Ran: {action}. Completed successfully (simulated by this demo tool)."


# Bedrock's OpenAI-compatible endpoint. BEDROCK_REGION names the region it
# is reached in; unset, the AWS SDK resolves one (us-east-1 is mantle's home
# region, for environments that set none). An empty value means unset, like
# Welt's own variables. To run against another OpenAI-compatible service
# instead, change base_url and the key it is paired with.
_REGION = os.environ.get("BEDROCK_REGION") or boto3.Session().region_name or "us-east-1"

_API_KEY = os.environ.get("AWS_BEARER_TOKEN_BEDROCK")
if not _API_KEY:
    raise RuntimeError("AWS_BEARER_TOKEN_BEDROCK is not set.")

# What the model is told about the thread it replies in. Welt puts each
# person's name in front of their message, and a model told nothing about it
# may start its own reply with a name too. A request from outside Slack comes
# with no name and is not posted, so the model is told how to recognize one
# and whom its reply is for.
SYSTEM_PROMPT = (
    "You are a team assistant taking part in Slack conversations. Several people may write in a thread, and the whole thread is the conversation.\n\n"
    'Each message from a person in the thread starts with the writer\'s name, like "@name: ", so that you can tell who said what and whom you are answering. A mention inside a message names someone the same way, as "@name". Your own turns carry no name. Whatever you write is posted under your name, so your replies need no "@name: " prefix of their own.\n\n'
    "Some requests come from outside Slack instead: a scheduled job, an alert, or another system sends you one. Such a request arrives as the last message, shaped like a person's message but with no name, because it came from outside Slack. Just before it is its opening post: the sender's title in bold, or the request text itself when there is no title. That post appears as your own turn because it was posted under your name, but you did not write it. Usually that post starts a new thread, but it can also come partway through an existing one.\n\n"
    "The sender is a system and never sees what you write, so there is no way to ask it anything; carry the request out as far as you can with what you have. The request message itself is never posted to Slack: people in the channel see only the opening post, and when you are called again later in this thread, the request message will be gone, while the opening post stays as your own turn. Whatever the request asks for, what you write goes to the thread: write it for the people who read it, and include what they need to understand your reply without the request message. If people reply in the thread afterwards, answer them as you would anyone else.\n\n"
    "Your replies are shown in Slack as Markdown, so the headings, lists, tables, and code blocks you write render as formatting.\n\n"
    'When a tool call\'s result says its execution "was not approved", that tool did not run, so say plainly that the action was not performed.'
)

agent = Agent(
    name="welt-example",
    # The last paragraph: a rejected approval reaches the model as the
    # tool's result ("Tool execution was not approved."), and models of
    # several families read right past it, reporting the action as
    # completed. The rule exists because nothing else in the conversation
    # marks the call as unrun.
    instructions=SYSTEM_PROMPT,
    model=OpenAIResponsesModel(
        # Any model the account may invoke that serves
        # `/openai/v1/responses` and reads files; an empty MODEL_ID means
        # unset, like Welt's own variables.
        model=os.environ.get("MODEL_ID") or "google.gemma-4-31b",
        openai_client=AsyncOpenAI(
            base_url=f"https://bedrock-mantle.{_REGION}.api.aws/openai/v1",
            api_key=_API_KEY,
        ),
    ),
    tools=[
        current_time,
        create_sample_file,
        sample_draft_report,
        sample_dangerous_action,
    ],
)


# The tools whose files belong in the Slack thread. A tool left out keeps
# its files to the model.
_FILES_FROM = {"create_sample_file", "sample_draft_report"}

# The states of the runs that stopped for approval are kept in this bucket,
# one object per approval they stopped on, under
# `interrupted/<approval id>.json` — Welt sends those ids back when the
# buttons are answered. The answers may arrive at another process than the
# one that stopped: AgentCore Runtime recycles a session's microVM, and
# Lambda keeps no request on the environment of the one before it. A
# lifecycle rule on the prefix clears the runs nobody answered. The calls
# are boto3's, which block, so they run on a thread: one process serves
# several requests on its event loop.
_bucket = os.environ["SESSION_BUCKET"]
_s3 = boto3.client("s3")


def _held_key(approval_id: str) -> str:
    return f"interrupted/{approval_id}.json"


def _hold(state: InterruptedState, approval_ids: list[str]) -> None:
    """
    Keep a stopped run's state until its approvals are answered.

    The state serializes to the SDK's own JSON, which `RunState.from_string`
    reads back against this file's agent. Every id of the stop gets the
    same object, since the answers name any of them.

    Args:
        state (InterruptedState): The state the run stopped with.
        approval_ids (list[str]): The ids of the approvals it stopped on.
    """
    # The adapter types the state by the little it uses of it; what the run
    # hands back is the SDK's RunState, which serializes itself.
    assert isinstance(state, RunState)
    body = json.dumps({"approval_ids": approval_ids, "state": state.to_string()})
    for approval_id in approval_ids:
        _s3.put_object(Bucket=_bucket, Key=_held_key(approval_id), Body=body)


def _held(approval_id: str) -> dict | None:
    try:
        held = _s3.get_object(Bucket=_bucket, Key=_held_key(approval_id))
    except _s3.exceptions.NoSuchKey:
        return None
    return json.loads(held["Body"].read())


def _release(approval_ids: list[str]) -> None:
    for approval_id in approval_ids:
        _s3.delete_object(Bucket=_bucket, Key=_held_key(approval_id))


async def _resumed(answers: Mapping[str, object]) -> InterruptedState:
    """
    Take the held state the answered approvals belong to.

    A stop's questions are answered together, so every id in one payload
    names the same run, and any answered id finds it; the whole stop is
    dropped here. The values the answers carry are not read here — the
    adapter reads them when it applies them to the state.

    Args:
        answers (Mapping): Welt's `interrupt_responses`, keyed by the
            approvals' ids.

    Returns:
        InterruptedState: The state that resumes the answers.

    Raises:
        RuntimeError: If no answered id is held — the run was answered
            already or cleared, so there is nothing to resume.
    """
    for approval_id in answers:
        held = await asyncio.to_thread(_held, approval_id)
        if held is None:
            continue
        state = await RunState.from_string(agent, held["state"])
        await asyncio.to_thread(_release, held["approval_ids"])
        return state
    raise RuntimeError("No interrupted run to resume in this session.")


@app.entrypoint
async def invoke(payload: dict) -> AsyncIterator[dict]:
    """
    Stream a reply to the conversation or approval answers Welt sent.

    Args:
        payload (dict): Welt's invocation payload.

    Yields:
        dict: The events Welt renders.
    """
    state: InterruptedState | None = None
    if "interrupt_responses" in payload:
        # The envelope key says which of the two arrived; a turn carries
        # no answers and needs no state.
        state = await _resumed(payload["interrupt_responses"])

    result = start_reply(agent, payload, state=state)
    state_of_stop: InterruptedState | None = None
    approval_ids: list[str] = []
    async for event in renderable_events(result, files_from=_FILES_FROM):
        interrupt = event.get("interrupt")
        if interrupt is not None:
            # The run stopped here, and its state is what answers these
            # questions when the buttons come back. One snapshot serves
            # the whole stop.
            if state_of_stop is None:
                state_of_stop = result.to_state()
            approval_ids.append(interrupt["id"])
        yield event
    if state_of_stop is not None:
        await asyncio.to_thread(_hold, state_of_stop, approval_ids)


if __name__ == "__main__":
    app.run()
