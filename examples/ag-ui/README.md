# AG-UI Agent

An OpenAI Agents SDK agent that speaks [AG-UI](https://docs.ag-ui.com), served by [ag-ui-openai-agents](https://pypi.org/project/ag-ui-openai-agents/). Welt talks to it without an adapter, so this example does not use welt-io-openai-agents. See Welt's [Agents That Speak AG-UI](https://github.com/iwamot/welt/blob/v0.12.0/docs/ag-ui.md).

It can tell the time, put a file in the thread, and ask for approval before a tool runs.

## Run Locally

The model runs on Amazon Bedrock through the OpenAI-compatible [`bedrock-mantle` endpoint](https://docs.aws.amazon.com/bedrock/latest/userguide/bedrock-mantle.html), so generate a [Bedrock API key](https://docs.aws.amazon.com/bedrock/latest/userguide/api-keys.html) first. Then download the single-file agent and start it with [uv](https://docs.astral.sh/uv/):

```sh
curl -O https://raw.githubusercontent.com/iwamot/welt-io-openai-agents/main/examples/ag-ui/main.py
AWS_BEARER_TOKEN_BEDROCK='<your Bedrock API key>' \
  uv run --with ag-ui-openai-agents --with "boto3[crt]" main.py
```

The server listens on port 8080. Connect Welt using its [local Quick Start](https://github.com/iwamot/welt/tree/v0.12.0#quick-start), with `AGENT_PROTOCOL=ag-ui` in Welt's environment.

`MODEL_ID` defaults to `google.gemma-4-31b`, and takes any model the endpoint serves through the Responses API. `BEDROCK_REGION` selects the endpoint's region; unset, it follows boto3's normal region resolution, then `us-east-1`. The default model is not in every region, and one without it answers with a 404 ("does not exist").

Ask "Give me a sample file" for a file, and "Run a dangerous action: restart staging" for the approval buttons.

## Approvals

The agent keeps no run that waits for approval: Welt sends the paused call back with the answer, and its signature shows that it is the one the run paused on. By default the signing secret lasts as long as the process, and an approval 15 minutes. For approvals to outlive the process and wait for a week, set both:

| Variable | Value |
|---|---|
| `AG_UI_OPENAI_AGENTS_APPROVAL_SECRET` | A secret of at least 32 bytes, such as what `openssl rand -hex 32` prints |
| `SESSION_BUCKET` | An S3 bucket where the agent records the approvals already answered, so that each runs once |

Create the bucket, and let S3 remove the records after a week, when their approvals have expired:

```sh
aws s3 mb 's3://<session-bucket>' --region '<region>'
aws s3api put-bucket-lifecycle-configuration --bucket '<session-bucket>' \
  --lifecycle-configuration '{"Rules":[{"ID":"expire-answered","Filter":{"Prefix":"answered/"},"Status":"Enabled","Expiration":{"Days":7}}]}'
```

The agent needs `s3:PutObject` on the bucket's objects under `answered/`. AWS credentials are resolved through the standard SDK chain; `boto3[crt]` supports credentials from `aws login`.

A call too large for Slack's message metadata, such as one that sends a long email, also needs [a bucket on Welt's side](https://github.com/iwamot/welt/blob/v0.12.0/docs/ag-ui.md#large-approvals).

## Deploy

For AgentCore Runtime, set `HOST=0.0.0.0` and the runtime's protocol to `AGUI`, as in [Deploy AG-UI servers in AgentCore Runtime](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-agui.html).
