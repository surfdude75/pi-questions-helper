# pi-questions-helper

`pi-questions-helper` is a Pi extension that helps draft replies to lengthy
assistant responses. It extracts questions from the last assistant reply,
collects your answers one by one, and prepares a reply in the prompt editor.

## Usage

Run the helper:

```text
/questions-helper
```

Configure output mode:

```text
/questions-helper mode qa
/questions-helper mode compose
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

## Modes

- `qa`: insert the exact extracted questions and your answers into the editor.
- `compose`: use a second isolated helper session to draft a concise reply while
  preserving all answer information. If completeness checks fail, the extension
  falls back to `qa` mode.

## Prompt review compatibility

If `pi-prompt-reviewer` is installed, the helper can prefix prepared drafts with
`\` so prompt review is bypassed when the draft is submitted.

```text
/questions-helper prompt-review-bypass auto
/questions-helper prompt-review-bypass on
/questions-helper prompt-review-bypass off
```
