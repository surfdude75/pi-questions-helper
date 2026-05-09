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

When the assistant explicitly provides alternatives or a recommended answer,
the helper shows them as a numbered list. If the assistant explicitly
recommended one of the items, the helper marks it and shows the reason when one
was given. Type a number and press Enter to copy that item into the answer
editor, then press Enter again to submit it or edit it first. You can always
ignore the list and type a direct answer instead.

## Output

The helper inserts the exact extracted questions and your answers into the
editor. The prepared reply is not submitted automatically, so you can edit it
before sending.
