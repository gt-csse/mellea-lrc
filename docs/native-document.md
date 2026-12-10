# Native source, citation fields, and histories

The native models retain source metadata, preprocessed text, exact character spans, and typed citation-field readings. Court, full reporter-locator, and pinpoint fields extend the existing case-name, date, and docket fields. These models serialize directly through Pydantic. See the [native validation guide](native-validation.md) to run the CLI and inspect its saved document.

```python
from mellea_lrc.model import PreprocessedDocument, PreprocessingMetadata, SourceMetadata, Span
from mellea_lrc.model.citations.fields import CaseNameField

source = PreprocessedDocument(
    text="Alpha v. Beta, 556 U.S. 662.",
    source_metadata=SourceMetadata(path="filing.txt"),
    preprocessing_metadata=PreprocessingMetadata(),
)
reading = CaseNameField.from_source(source.text, Span(0, 13), node_id="read-name")
assert reading.get_normalized().plaintiff == "Alpha"
assert CaseNameField.model_validate_json(reading.model_dump_json()) == reading
assert PreprocessedDocument.model_validate_json(source.model_dump_json()) == source
```

Each field holds its exact quote, span, producing `node_id`, and typed normalization. Case names distinguish adversarial, in-re, ex-parte, partial, and unstated forms. Dates preserve their available precision. Docket numbers remain opaque, and docket entries are separate fields.

`normalizable=False` preserves an unsuccessful reading with an explicit error; `get_normalized()` raises rather than returning a silent null. Source quotes are checked against their spans, including through `validate_source()` after loading. Model-supplied case-name normalization still requires an exact source quote.

Court fields retain the written label and resolve it to a canonical `courts-db` identity. An inferred court accepts a known court ID without inventing a quote or source span. Unrecognized or ambiguous written labels remain explicit failed readings.

Full reporter locators retain the entire written volume, reporter, and opening-page quote. A shared eyecite-based reader tolerates PDF whitespace and tightly joined reporter components while preserving their original offsets. Successful normalization requires one complete locator and a resolved reporter edition; unresolved spellings are not silently stored as normalized reporter identities.

Pinpoint fields normalize pages, star pages, paragraphs, inclusive ranges, and footnotes into typed targets. Abbreviated ranges are expanded, and ambiguous page/footnote lists remain failed readings. These are interpretations of written citation fields, not judgments about an opinion's substantive support or page correctness.

```python
from mellea_lrc.model.citations.fields import CourtField, FullReporterLocator, PinCiteField, PinCiteKind

court_text = "D. Md."
court = CourtField.from_source(court_text, Span(0, len(court_text)), node_id="read-court")
assert court.get_normalized().id == "mdd"

locator_text = "556 U.S. 662"
locator = FullReporterLocator.from_source(locator_text, Span(0, len(locator_text)), node_id="read-locator")
assert locator.get_normalized().edition == "U.S."
assert FullReporterLocator.model_validate_json(locator.model_dump_json()) == locator

pin_text = "at *10–12"
pin = PinCiteField.from_source(pin_text, Span(0, len(pin_text)), node_id="read-pinpoint")
assert pin.get_normalized()[0].kind is PinCiteKind.STAR
assert (pin.get_normalized()[0].first, pin.get_normalized()[0].last) == (10, 12)
```

## Full citation occurrences and decision histories

`FullReporterCitation` and `FullDocketCitation` combine the field types into immutable occurrences. The initial locator belongs to a creation node. Calling `record()` adds a later decision node; named field methods append readings under that node and return a new citation. One decision can update several fields, with at most one reading per field. Every history follows the owning citation's node order.

```python
from mellea_lrc.model.citations import FullReporterCitation, latest

text = "Alpha v. Beta, 556 U.S. 662 (2009)."
locator_start = text.index("556 U.S. 662")
citation = FullReporterCitation.from_locator(
    citation_id="reporter:1",
    substage="discover_locators",
    source=text,
    span=Span(locator_start, locator_start + len("556 U.S. 662")),
)
initial = citation.record("read_fields").with_case_name(text, Span(9, 13))
corrected = initial.record("review_identity").with_case_name(text, Span(0, 13))

assert initial.get_case_name().as_citation() == "Beta"
assert corrected.get_case_name().as_citation() == "Alpha v. Beta"
assert len(corrected.case_name) == 2
assert corrected.case_name[0] == initial.case_name[0]
assert corrected.case_name[-1].node_id == corrected.nodes[-1].id
assert latest(corrected.locator).edition == "U.S."

loaded = FullReporterCitation.model_validate_json(corrected.model_dump_json())
assert loaded == corrected
loaded.validate_source(text)
```

Quoted readings, inferred courts, and explicit absence decisions remain distinct. `with_case_name_not_stated()`, `with_court_not_stated()`, `with_date_not_stated()`, and `with_pin_cite_not_stated()` append a `NotStatedField` without deleting earlier quotes. Empty histories represent unread fields; an unread pinpoint is `None`. `current_reading()` returns the latest quoted or inferred field, or `None` for an unread or explicitly absent field. `latest()` returns its normalized value and raises when the latest quoted reading failed normalization, rather than falling back to an older successful value.

Docket citations additionally retain entry readings and support rereading the number within the same written locator. Loading checks node ownership, history order, and each locator's fixed source site. `validate_source()` checks every historical field quote against the owning text, including readings superseded by corrections or absence.

## Model field predictions

A citation can retain one `MLFieldReading` under a decision node. The reading records the model, revision, variant, context span, and any predicted case name, court, date, or pinpoint spans. The document checks each span against the source and requires the context to contain the citation's locator. The raw prediction remains separate from normalized field histories and is available when replaying its substage.

### ML-cite span reader

Install the optional reader with `uv sync --extra ml-cite`. The `mellea_lrc.extraction.field_readers.ml_cite` package provides `get_ml_reader()` and `MLReaderConfig`. Set the checkpoint repository or local directory, revision, variant, device, context sizes, and batch size in the config. `predict_many(source, locators)` returns one `MLFieldPrediction` per locator in input order. Each prediction uses offsets in the original document text.

The reader loads a checkpoint on first use and reuses it for later batches with the same configuration. It reduces oversized context windows while keeping the target locator intact. Rule-based extraction can run without loading the optional reader or its model dependencies.

Pass that configuration as `ml_cite` to `grow_roots(document, ml_cite=config)` or `read_root_fields(discovered, ml_cite=config)` to enable ML-cite for full citations. Names, courts, and dates use a model span when it belongs to the citation's source window and normalizes successfully. Otherwise the existing rules read the field. Docket entries and pinpoints use their deterministic readers.

The workflow saves raw predictions together at `grow_roots.read_root_fields.predict_fields_ml`, after colocation and before resolution. Resuming from that checkpoint uses the saved predictions without loading the model. Rewind before the prediction checkpoint to change the model, or before case-name resolution to enable ML-cite on a rule-only run.

## Document collections and replayable checkpoints

`Document.from_preprocessed()` carries the source text and its provenance into an ordered collection of full citations. `add_citation()` and `replace_citation()` return new documents. The collection checks citation IDs, source order, every historical quote, and append-only decision and reading histories. New readings belong to new decision nodes.

`complete_substage()` records an atomic completion event, including a run that made no citation changes. `get_substage()` reconstructs the citation collection and field histories at that boundary. Later corrections remain available in the current document, while earlier checkpoints retain their original readings after a JSON round trip.

```python
from mellea_lrc.model import Document

document = Document.from_preprocessed(
    PreprocessedDocument(
        text=text,
        source_metadata=SourceMetadata(path="filing.txt"),
        preprocessing_metadata=PreprocessingMetadata(),
    )
)
discovered = document.add_citation(citation).complete_substage("discover_locators")
read = discovered.replace_citation(initial).complete_substage("read_fields")
reviewed = read.replace_citation(corrected).complete_substage("review_identity")
finished = reviewed.complete_substage("unchanged_review")

restored = Document.model_validate_json(finished.model_dump_json())
assert restored == finished
assert restored.get_substage("discover_locators") == discovered
assert restored.get_substage("read_fields") == read
assert restored.get_substage("review_identity") == reviewed
assert restored.get_substage("unchanged_review") == finished
assert restored.get_substage("discover_locators").citations[0].pin_cite is None
assert restored.substage_runs == ("discover_locators", "read_fields", "review_identity", "unchanged_review")
```

A document commits one pending substage at a time. Completed substages remain closed, and checkpoint loading checks that citation decisions follow the recorded event order.

## Resume model reviews

Open a `mellea_lrc.llm.journal.ReviewJournal` around the native reporter and docket identity reviews to retain completed model responses between document checkpoints. The journal belongs to one run. Its caller supplies a stable fingerprint of the source and execution configuration and owns the run directory while it is active.

```python
from mellea_lrc.llm.journal import ReviewJournal
from mellea_lrc.workflows.review_reporter_roots import review_reporter_roots

with ReviewJournal(run_directory / "reviews", run_fingerprint=fingerprint):
    reviewed = await review_reporter_roots(document, checkpoint=save)
```

A resumed review reuses a matching saved decision and its repair history. A review interrupted before a complete response is saved can make another request. The journal stores response records and request fingerprints. Model credentials and request configuration stay out of the journal.

## Native locator discovery

`find_full_reporter_locators()` and `find_docket_locators()` are exported from `mellea_lrc.extraction`. Each accepts a native `Document` and returns a new document with full citation occurrences in source order. Quotes and character spans refer to the unchanged preprocessed text, and repeated locators remain separate occurrences.

Reporter discovery uses the shared reporter reader. Docket discovery reads explicitly labelled federal CM/ECF numbers, such as `Case No. 1:24-cv-00123`; it preserves the number's spelling. Discovery reads only the locator. Case names, courts, dates, pinpoints, and docket entries remain unread, and no root identity is assigned.

```python
from mellea_lrc.extraction import find_docket_locators, find_full_reporter_locators
from mellea_lrc.model import (
    Document,
    PreprocessedDocument,
    PreprocessingMetadata,
    SourceMetadata,
)

document = Document.from_preprocessed(
    PreprocessedDocument(
        text="Case No. 1:24-cv-00123, 556 U.S. 662.",
        source_metadata=SourceMetadata(path="filing.txt"),
        preprocessing_metadata=PreprocessingMetadata(),
    )
)
reporters = find_full_reporter_locators(document)
discovered = find_docket_locators(reporters)

assert [citation.locator[0].quote for citation in discovered.citations] == [
    "Case No. 1:24-cv-00123",
    "556 U.S. 662",
]
assert all(citation.case_name == citation.court == citation.date == () for citation in discovered.citations)
assert all(citation.pin_cite is None for citation in discovered.citations)

reporter_substage = "grow_roots.discover_root_locators.find_full_reporter_locators"
docket_substage = "grow_roots.discover_root_locators.find_docket_locators"
restored = Document.model_validate_json(discovered.model_dump_json())
assert restored.substage_runs == (reporter_substage, docket_substage)
assert restored.get_substage(reporter_substage) == reporters
assert restored.get_substage(docket_substage) == discovered
```

Each call commits its named substage even when it finds no locators. A completed substage cannot run again. These native discovery functions are separate from the existing `extract()` API described in [Extraction](Extraction.md).

For model-assisted docket discovery, await
`discover_root_locators_with_docket_review(document)` from
`mellea_lrc.workflows.grow_roots`, then pass the resulting document to
`grow_roots()` for field reading and grouping. The optional pass runs after both
rule scanners. It presents up to 64 uncovered sites in source order, with at
most 170 characters of filing context on each side. An accepted decision must
reproduce the proposed locator and docket number. Reviews, including declined
sites and exhausted repairs, are saved at the discovery checkpoint. The run
journal can reuse completed model responses if a request interrupts this pass.

## Colocations and source windows

`resolve_colocations()` gives adjacent full locators a shared parsing context, separate from case identity. Group assignments append to each citation's history; `document.colocations` derives the current groups. The substage uses the conservative `stable()` rules and saves a replayable checkpoint.

`before()` and `after()` return a text window and its source offset. Every member uses the group's outer edges, bounded by the nearest other full locator and the requested character limit.

```python
from mellea_lrc.config.extraction import stable
from mellea_lrc.extraction import find_full_reporter_locators, resolve_colocations
from mellea_lrc.model import Document, PreprocessedDocument, PreprocessingMetadata, SourceMetadata
from mellea_lrc.model.citation_windows import after, before

document = Document.from_preprocessed(
    PreprocessedDocument(
        text="Smith v. Jones, 347 U.S. 483, 74 S. Ct. 686 (1954).",
        source_metadata=SourceMetadata(path="filing.txt"),
        preprocessing_metadata=PreprocessingMetadata(),
    )
)
discovered = find_full_reporter_locators(document)
grouped = resolve_colocations(discovered, rules=stable())
first, second = grouped.citations

assert grouped.colocations[0].citation_ids == (first.id, second.id)
assert before(grouped, second, 160) == ("Smith v. Jones, ", 0)
assert after(grouped, first, 120)[0] == " (1954)."
restored = Document.model_validate_json(grouped.model_dump_json())
assert restored.get_substage("grow_roots.read_root_fields.resolve_colocations") == grouped
assert restored.get_substage("grow_roots.discover_root_locators.find_full_reporter_locators") == discovered
```

## Deterministic field reading

The native field readers append source-grounded names, courts, dates, pinpoints, and docket entries to the discovered citations. Names, courts, and dates use the shared colocation context. A pinpoint is read next to its own locator, and a docket entry is attached only when it has an unambiguous adjacent owner. Each reader saves its own checkpoint.

```python
from mellea_lrc.extraction import (
    find_docket_locators,
    find_full_reporter_locators,
    resolve_case_names,
    resolve_colocations,
    resolve_courts,
    resolve_dates,
    resolve_docket_entries,
    resolve_pin_cites,
)
from mellea_lrc.model import Document, PreprocessedDocument, PreprocessingMetadata, SourceMetadata

source = PreprocessedDocument(
    text="Alpha v. Beta, No. 1:24-cv-00123, 2024 WL 1234567, at *5 (D. Ariz. 2024).",
    source_metadata=SourceMetadata(path="filing.txt"),
    preprocessing_metadata=PreprocessingMetadata(),
)
discovered = find_docket_locators(find_full_reporter_locators(Document.from_preprocessed(source)))
grouped = resolve_colocations(discovered)
readings = resolve_docket_entries(grouped)
for read in (resolve_case_names, resolve_courts, resolve_dates, resolve_pin_cites):
    readings = read(readings)

docket, reporter = readings.full_locators
assert docket.case_name[-1].quote == reporter.case_name[-1].quote == "Alpha v. Beta"
assert docket.court[-1].quote == reporter.court[-1].quote == "D. Ariz."
assert docket.date[-1].quote == reporter.date[-1].quote == "2024"
assert docket.get_pin_cite() is None
assert reporter.pin_cite[-1].quote == "*5"
assert readings.get_substage(grouped.substage_runs[-1]) == grouped
```

## Citation roots

`form_roots()` groups full citations by matching normalized reporter locators or matching docket numbers with the same normalized court. The first occurrence in each group represents the root. Every occurrence retains its own source span and field history, and each root assignment is recorded under a decision node.

An unresolved reporter locator or a docket number without a known court forms a separate root. Run the court reader before forming roots. Colocations supply parsing context, while root grouping uses the locator and court readings.

```python
from mellea_lrc.extraction import find_full_reporter_locators, form_roots, resolve_colocations, resolve_courts
from mellea_lrc.model import Document, PreprocessedDocument, PreprocessingMetadata, SourceMetadata
from mellea_lrc.model.citations import latest

source = PreprocessedDocument(
    text="See 347 U.S. 483. Later, 347 U.S. 483.",
    source_metadata=SourceMetadata(path="filing.txt"),
    preprocessing_metadata=PreprocessingMetadata(),
)
grouped = resolve_colocations(find_full_reporter_locators(Document.from_preprocessed(source)))
result = form_roots(resolve_courts(grouped))
first, second = result.citations

assert result.roots == (first,)
assert latest(second.root_id) == first.id
assert first.locator_span != second.locator_span
restored = Document.model_validate_json(result.model_dump_json())
assert restored.get_substage("grow_roots.read_root_fields.resolve_colocations") == grouped
assert restored.get_substage("grow_roots.form_root_groups.form_roots") == result
```

## Review similar docket roots

After deterministic root grouping, call `reassign_docket_roots()` from
`mellea_lrc.workflows.reassign_docket_roots` before docket lookup or short-form
attribution. It sends similar docket roots and their bounded filing context to
a structured review. A qualifying group keeps the earliest root and moves
every occurrence attached to the other roots. The saved partition, failed
reviews, and prior root assignments remain available in the document history.
The rule-only `grow_roots()` entry point can still run on its own.

## The native root workflow

`grow_roots()` discovers full locators, reads their fields, and assigns them to roots. It records a checkpoint after each substage and after each of the three stages. Use `get_substage()` or `get_stage()` to replay the exact document at that boundary.

```python
from mellea_lrc.model import Document
from mellea_lrc.workflows import grow_roots

checkpoints = []
roots = grow_roots(document, checkpoint=checkpoints.append)
saved = roots.get_stage("grow_roots.discover_root_locators")
restored = Document.model_validate_json(saved.model_dump_json())
assert grow_roots(restored) == roots
```

Pass a callback to save each checkpoint as it completes. Resume with the same extraction rules and a completed prefix of the workflow. The atomic readers remain available for custom sequences.

## Short reporter locators

`short_reporter_readings()` finds written short reporter locators such as `347 U.S. at 489`, using the same tokenizer as full reporter discovery. `ShortReporterLocator` retains the exact quote and span and normalizes the volume and reporter edition. A pinpoint can be read separately with `PinCiteField`.

```python
from mellea_lrc.model import Span
from mellea_lrc.model.citations.fields import ShortReporterLocator
from mellea_lrc.parsing.reporters import short_reporter_readings

text = "See 347  U. S. at 489–90."
(reading,) = short_reporter_readings(text)
locator = ShortReporterLocator.from_source(text, Span(*reading.span), node_id="read-short-locator")
assert locator.quote == "347  U. S. at 489–90"
assert locator.get_normalized().edition == "U.S."
```

## Discover short citation occurrences

`discover_short_citations()` adds native short reporter, Id./Ibid., and named supra citations in source order. When roots are available, it also records named references such as `Alpha, at 489`. A named reference keeps the exact case-name and pinpoint spans at its creation node. The pass leaves authority attribution to subsequent processing.

```python
from mellea_lrc.extraction import discover_short_citations
from mellea_lrc.model import Document, PreprocessedDocument, PreprocessingMetadata, SourceMetadata

source = PreprocessedDocument(
    text="See 347 U.S. at 489; Id. at 490; Smith, supra, at 491.",
    source_metadata=SourceMetadata(path="filing.txt"),
    preprocessing_metadata=PreprocessingMetadata(),
)
document = discover_short_citations(Document.from_preprocessed(source))
short, reference, named = document.short_citations
assert short.locator[0].quote == "347 U.S. at 489"
assert reference.get_pin_cite()[0].first == 490
assert named.locator[0].get_normalized().antecedent == "Smith"
assert document.get_substage("discover_short_citations") == document
```

Pass the result of `grow_roots()` when full citations and their checkpoints are also needed. `document.citations` lists both full and short occurrences, and `document.full_locators` and `document.roots` retain their full-citation meaning.

## Attribute short citations to roots

After forming roots and discovering short citations, call `attribute_short_citations(document)`. A short reporter form uses earlier citations in the same reporter volume and checks the adjacent case name when present. A named supra uses earlier case names. A name-and-pin reference can attach to a unique matching root anywhere in the filing. Ambiguous references retain all matching candidates for later review. Id./Ibid. follows the immediately preceding resolved citation once that authority has appeared in full. Unresolved or noncase citations interrupt an Id. chain. The checkpoint records candidate roots and decisions and preserves exact source readings.

```python
from mellea_lrc.extraction import attribute_short_citations, discover_short_citations
from mellea_lrc.model import Document, PreprocessedDocument, PreprocessingMetadata, SourceMetadata
from mellea_lrc.model.citations import latest
from mellea_lrc.workflows import grow_roots

source = PreprocessedDocument(
    text="Alpha v. Beta, 347 U.S. 483 (1954). Alpha, 347 U.S. at 489. Id. at 490.",
    source_metadata=SourceMetadata(path="filing.txt"),
    preprocessing_metadata=PreprocessingMetadata(),
)
discovered = discover_short_citations(grow_roots(Document.from_preprocessed(source)))
document = attribute_short_citations(discovered)
assert all(latest(item.root_id) == document.roots[0].id for item in document.short_citations)
assert document.get_substage("discover_short_citations") == discovered
```

## Retrieve docket root evidence

After `grow_roots`, use `mellea_lrc.workflows.retrieve_docket_root_evidence` to search CourtListener's docket and opinion records for each distinct docket root. It searches the written docket number and, where available, the final two groups of digits. The checkpoint stores each query, response page, and candidate's position in the original results. The shortlist uses docket-number similarity to prepare evidence for later identity review.

The function accepts a CourtListener `client` and a `checkpoint` callback. It retains retrieved pages when a search fails or reaches the page limit. An explicit cooldown can defer the remaining root searches, and the checkpoint records that outcome. Calling the workflow again with the same completed checkpoint reuses its evidence. Rewind to the preceding checkpoint to run the searches again.

## Review docket root identities

In `mellea_lrc.workflows.review_docket_roots`, call
`review_courtlistener_docket_roots()` after retrieving CourtListener evidence.
The reviewer sees each saved shortlist and uses its original candidate indices.
Use `docket_roots_for_govinfo()` to select roots for fallback retrieval, then
call `review_govinfo_docket_roots()`. Each review retains its model attempts,
filing-grounded corrections, and selected record or reason the review ended.
The review functions also accept an injected reviewer and a checkpoint callback.

Call `judge_docket_root_identities()` to derive a verdict from the selected
record's comparisons with the filing. It compares a CourtListener docket's
initiation date for chronological compatibility, an opinion record's filing
date for agreement, and a GovInfo package's encoded filing year only as a
compatibility hint.

## Retrieve GovInfo fallback evidence

After the CourtListener docket evidence step, pass the docket root IDs that need a fallback search to `mellea_lrc.workflows.retrieve_govinfo_docket_evidence`. The workflow searches GovInfo's USCOURTS packages by the written docket number and saves response pages, candidate shortlists, and any lookup failures. Set `GOVINFO_API_KEY` for live search or pass a search client.

The saved checkpoint is reusable with the same selection of roots. The fallback records a deferred outcome for roots it skips during a provider cooldown. Rewind to the CourtListener checkpoint to change the selection or retry the searches.

## Retrieve reporter root opinions

After reporter identity checking, call `mellea_lrc.workflows.retrieve_reporter_root_opinions` to prepare opinions for content review. It follows the cluster selected by the saved rule or model decision and retrieves each distinct linked writing, including concurrences and dissents. The checkpoint keeps the original text formats and records unavailable or empty writings. A reporter root needs a numeric CourtListener cluster ID for this step.

Pass a CourtListener `client` or a `checkpoint` callback as needed. Resuming the saved retrieval with the same identity decisions reuses its evidence. If identity decisions change, rewind before opinion retrieval and run the step at the updated identity checkpoint.

## Index pages in retrieved opinions

After retrieving reporter root opinions, call `mellea_lrc.workflows.index_reporter_root_opinion_pages` to render each writing and save its page or paragraph markers. Indexed spans refer to the saved rendered text. The index identifies which original CourtListener text format it uses and keeps separate reporter namespaces where the source marks them.

The workflow also retains writings supplied as plain text or returned without pagination. It can infer an edition from the selected cluster's reporter citations when exactly one citation fits the observed labels. The saved page index retains the retrieval node and can be replayed through the usual document checkpoint API.

## Resolve citation pinpoints to indexed pages

After indexing reporter-root opinions, call `mellea_lrc.workflows.resolve_reporter_citation_pages`. The workflow uses each attached occurrence's written locator and pinpoint. An `Id.` can inherit a pinpoint from the immediately preceding same-root citation. An intervening authority breaks that chain.

The checkpoint records the root index, original field readings, and candidate writings for each requested label. A label with one confirmed candidate resolves directly. Multiple writings, unconfirmed namespaces, and missing labels remain available for later review. Oversized ranges retain a separate outcome and the original reading.
