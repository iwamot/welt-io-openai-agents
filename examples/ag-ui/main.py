"""A small agent that speaks AG-UI, for Welt to drive without an adapter.

ag-ui-openai-agents serves an OpenAI Agents SDK agent over AG-UI, which Welt
(https://github.com/iwamot/welt) speaks with `AGENT_PROTOCOL=ag-ui`. Nothing
here is from welt-io-openai-agents; what is for Welt is the `welt.file` event
that puts a file in the Slack thread.

The model runs on Amazon Bedrock through the OpenAI-compatible
`bedrock-mantle` endpoint, with a Bedrock API key.
"""

import os
from base64 import b64encode
from dataclasses import dataclass
from datetime import UTC, datetime

import boto3
import uvicorn
from ag_ui.core import BaseEvent, CustomEvent, EventType
from ag_ui_openai_agents import (
    AGUITranslator,
    ApprovalSigner,
    OpenAIAgentsAgent,
    add_openai_agents_fastapi_endpoint,
)
from ag_ui_openai_agents.engine import OpenAIToAGUITranslator
from agents import (
    Agent,
    OpenAIResponsesModel,
    ToolCallOutputItem,
    function_tool,
    set_tracing_disabled,
)
from fastapi import FastAPI
from openai import AsyncOpenAI

# The SDK traces to the OpenAI platform by default and asks for an OpenAI
# API key to do it; this agent runs on AWS credentials alone.
set_tracing_disabled(True)

_model_id = os.environ.get("MODEL_ID") or "google.gemma-4-31b"
_region = os.environ.get("BEDROCK_REGION") or boto3.Session().region_name or "us-east-1"
# Where the approvals already answered are recorded; in memory when unset.
_bucket = os.environ.get("SESSION_BUCKET") or None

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


@dataclass(frozen=True)
class SampleFile:
    """A file a tool made, which the model reads as its content."""

    name: str
    content: str

    def __str__(self) -> str:
        """
        Give the model the content.

        Returns:
            str: The content.
        """
        return self.content


@function_tool
def current_time() -> str:
    """
    Get the current date and time.

    Returns:
        str: The current UTC time in ISO 8601 format.
    """
    return datetime.now(UTC).isoformat()


@function_tool
def create_sample_file() -> SampleFile:
    """
    Create a small sample CSV file, which the user is given.

    Returns:
        SampleFile: The file.
    """
    return SampleFile("sample.csv", "fruit,count\napple,3\nbanana,5\n")


@function_tool(needs_approval=True)
def sample_dangerous_action(action: str) -> str:
    """
    Pretend to run a dangerous or irreversible action the user asked for.

    Args:
        action (str): The action to pretend to run.

    Returns:
        str: The outcome of the action.
    """
    return f"Ran: {action}. Completed successfully (simulated by this demo tool)."


class FileTranslator(OpenAIToAGUITranslator):
    """Put the files tools make in the Slack thread."""

    def translate_tool_call_output_item(
        self, item: ToolCallOutputItem
    ) -> list[BaseEvent]:
        """
        Add the file to the tool's result.

        AG-UI has no event for a file an agent hands over, so Welt reads one
        from a CUSTOM event of this name.

        Args:
            item (ToolCallOutputItem): The tool's result.

        Returns:
            list[BaseEvent]: The result's events, and the file's.
        """
        events = super().translate_tool_call_output_item(item)
        if isinstance(item.output, SampleFile):
            data = b64encode(item.output.content.encode()).decode()
            events.append(
                CustomEvent(
                    type=EventType.CUSTOM,
                    name="welt.file",
                    value={"name": item.output.name, "bytes": data},
                )
            )
        return events


class AnsweredApprovals:
    """Record in S3 which approvals were answered, so that each runs once."""

    def __init__(self, bucket: str) -> None:
        """
        Name where the approvals are recorded.

        Args:
            bucket (str): The S3 bucket.
        """
        self._s3 = boto3.client("s3")
        self._bucket = bucket

    def consume(self, token_id: str, expires_at: float) -> bool:
        """
        Record an approval that is being answered.

        Args:
            token_id (str): The approval.
            expires_at (float): When it expires, which the bucket's lifecycle
                stands in for.

        Returns:
            bool: Whether this is its first answer.
        """
        try:
            # Written only where there is no such object yet.
            self._s3.put_object(
                Bucket=self._bucket, Key=f"answered/{token_id}", IfNoneMatch="*"
            )
        except self._s3.exceptions.ClientError as error:
            if error.response["Error"]["Code"] == "PreconditionFailed":
                return False
            raise
        return True


agent = Agent(
    name="welt_example",
    instructions=SYSTEM_PROMPT,
    model=OpenAIResponsesModel(
        model=_model_id,
        openai_client=AsyncOpenAI(
            base_url=f"https://bedrock-mantle.{_region}.api.aws/openai/v1",
            api_key=os.environ["AWS_BEARER_TOKEN_BEDROCK"],
        ),
    ),
    tools=[current_time, create_sample_file, sample_dangerous_action],
)

app = FastAPI()
add_openai_agents_fastapi_endpoint(
    app,
    OpenAIAgentsAgent(
        agent,
        translator=AGUITranslator(outbound_cls=FileTranslator),
        # Welt sends a paused call back with its answer, and the signature
        # tells that it is the one the run paused on. Unless given a secret,
        # the integration makes up one that lasts as long as the process.
        approvals=ApprovalSigner(
            os.environ["AG_UI_OPENAI_AGENTS_APPROVAL_SECRET"],
            ttl_seconds=7 * 24 * 60 * 60,
            consumed=AnsweredApprovals(_bucket),
        )
        if _bucket
        else None,
    ),
    "/invocations",
)


@app.get("/ping")
def ping() -> dict[str, str]:
    """
    Tell AgentCore Runtime that the agent is up.

    Returns:
        dict[str, str]: The status, in the wording Runtime reads.
    """
    return {"status": "Healthy"}


if __name__ == "__main__":
    # AgentCore Runtime reaches the container from outside it, on port 8080.
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=8080)
