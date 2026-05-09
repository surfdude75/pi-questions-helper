# pi-questions-helper

`pi-questions-helper` is a Pi extension that helps draft replies to lengthy
assistant responses. It extracts questions from the last assistant reply,
collects your answers one by one, and prepares a Q&A reply in the prompt
editor.

## Usage

Run the helper:

```text
/questions-helper
```

Configure helper model and thinking:

```text
/questions-helper model auto
/questions-helper model <model-pattern>
/questions-helper thinking off|minimal|low|medium|high|xhigh
```

Show status or help:

```text
/questions-helper status
/questions-helper help
```

## Answering questions

The question reply interface shows the helper model, thinking level, token
usage, and cost for the question extraction run.

When the assistant explicitly provides alternatives, the helper shows them as a
numbered list. Type a number and press Enter to copy that alternative into the
answer editor, then press Enter again to submit it or edit it first. You can
always ignore the alternatives and type a direct answer instead.

## Output

The helper inserts the exact extracted questions and your answers into the
editor. The prepared reply is not submitted automatically, so you can edit it
before sending.
