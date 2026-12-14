# Run native citation validation

Use `mellea-lrc validate --native` to check a full filing and save its citation
readings, evidence, and judgments in a native `Document`. The CLI also saves
completed work so you can continue an interrupted run.

## Set up the model and retrieval

From a repository checkout, copy `.env.example` to `.env` and fill in the
CourtListener token and OpenAI-compatible model settings listed in the
[README](../README.md#how-to-use-mellea-lrc). Add `GOVINFO_API_KEY` for filings
that need GovInfo search. Export these settings in your shell or load them with
`uv run --env-file .env`.

## Start a run

```bash
uv run --env-file .env mellea-lrc validate --native \
  --from-file examples/sample-filing.txt --output document.json
```

Replace the sample path with a PDF, DOCX, or text file. To check pasted text,
pass it as the source argument without `--from-file`. Include the surrounding
argument so the reviewer can see the proposition attributed to the citation.

Choose a new `--output` path for each run. The native command uses that path
for the final JSON and creates a sibling directory ending in `.run`.

| Option | Effect |
| --- | --- |
| `--identity-only` | Run identity checking and short-citation attribution, then finish before content checking. |
| `--retrospective-date YYYY-MM-DD` | Limit independent document-body corroboration to dated sources available by that date. Direct authority lookup still runs. |
| `--ml-cite-config FILE` | Read optional ML-cite settings from an `MLReaderConfig` JSON file. Use `uv run --extra ml-cite` to include the model dependencies. |

## Read the result

Open `document.json` after the CLI reports completion. Use the citation
records to follow the checks for a particular authority or use.

- `identity_judgments` records whether the evidence confirms, partly corroborates,
  contradicts, or leaves a citation's identity unresolved. References attached to a root
  share that root's identity assessment.
- `reporter_content_judgments` records substantive support for each reviewed use.
  The stored verdicts are `CORRECT_PINCITE` for supported content,
  `WRONG_PINCITE` for an adverse content judgment, and `UNDETERMINED` for an
  unresolved review.
- `page_assessment.correct_page` records whether grounded evidence was located
  at the written pinpoint. Read it with the content verdict and the evidence
  passage. A passage on the cited page can explain a judgment even when it gives
  no support for the attributed proposition. A `null` value means the page
  assessment is unknown.
- `nodes` links readings and judgments to the steps that produced them.
  `runs` lists completed stages and substages. Source spans refer to the stored
  preprocessed filing text or the saved rendered opinion.

A completed run can contain unresolved judgments or omitted content reviews.
For example, the workflow skips content review for table-of-authorities entries
and occurrences without a written or inherited pinpoint. Treat a missing
content judgment as an absence of coverage.

To load the saved artifact from Python:

```python
from pathlib import Path

from mellea_lrc.model import Document

document = Document.model_validate_json(Path("document.json").read_bytes())
for citation in document.citations:
    for judgment in citation.reporter_content_judgments[-1:]:
        print(citation.id, judgment.verdict.value, judgment.page_assessment.correct_page)
```

See the [native model guide](native-document.md) for source spans, decision
histories, and checkpoint inspection.

## Resume an interrupted run

```bash
uv run --env-file .env mellea-lrc resume document.json
```

Pass the original output path even if `document.json` has yet to be published.
Keep the source file at its original path, the `document.json.run/` directory,
and the same implementation and model routing settings. The saved run restores
its original options. If the CLI reports a provider cooldown, resume after the
reported time.

| File in `document.json.run/` | Purpose |
| --- | --- |
| `run.json` | The saved input, run options, status, and any retry time. |
| `checkpoint.json` | The latest completed document checkpoint, once a substage has completed. |
| `reviews/` | Completed model reviews and their attempts, available for reuse when the saved request matches. |
| `failed-checkpoints/` | Diagnostic snapshots when a retrieval substage records a retryable provider failure. |

A review interrupted before its outcome was saved may need another model
request. Resuming a completed run verifies and reuses the published document.
