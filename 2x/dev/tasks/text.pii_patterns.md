# `text.pii_patterns`

The stretches of a text that have the form of a contact detail, an identifying number, a numeric date or an age over 89, each with its category and a score. Names and places are not among them.

**Helps answer:** [What private information is present, and how is it removed?](../questions/private-information/index.html)

**Used for:** Marking, on any computer and with no model, the details that have a fixed form, beside what `text.pii_spans` finds.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-text-pii-patterns)

</div>

## What you get

### `spans` (TextSpans)

- **Units:** Character offsets into the text; the categories CONTACT, DATE_TIME and ID.
- **Time resolution:** Character-exact.

## Example

```python
import senselab as sl

result = sl.text.pii_patterns("text text")
spans = result.outputs["spans"]
```

## Limits and accuracy

- It does not find names, places, organizations, health conditions or other identifying details, dates in words or years, ZIP codes, card numbers, or bare ten-digit numbers. It is never enough alone to make a text safe to share.
- It finds e-mail addresses, web and IPv4 addresses, telephone numbers of ten digits with separators, such as 617-555-0142, US social security numbers written 123-45-6789 or 123 45 6789, dates written 4/5/1971 or 1971-04-05, and a number after a label such as `MRN` or `account number`, over all its groups of digits. IPv6 addresses, other telephone forms, other labels, and other numbers without a label are not found.
- It finds ages over 89 only in these phrasings: `94 years old`, `94 years of age`, `94 yrs old`, `94 y/o`, `aged 94`, `turned 94`, `I am 94` and `she is 94`, `over 94`, `in her late nineties`, and the same with the number in words. Another phrasing, such as `94 last May`, is not found.
- The labels and the age phrases are English.
- Its spans are of the type and categories of those of `text.pii_spans`, so `audio.redact` takes either. No tool joins two such results: to mask a recording by both, give `audio.redact` one of them, then give its masked audio to `audio.redact` again with the other.
- Its accuracy is not evaluated.
- Positions count the characters of the text in the Unicode form NFC, where a letter and its accent are one character. To cut your own text by them, first use `unicodedata.normalize("NFC", text)`.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `patterns` (stack `dsp`) | Regular expressions, on any computer, with no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Find private details by their form, with no model; names, places and much else are not found.

Not found: names, places, organizations, health conditions and other identifying details, dates in words, years,
ZIP codes, card numbers and bare ten-digit numbers. So this is never enough alone to make a text safe to share.

Found: e-mail addresses, web and IPv4 addresses, telephone numbers of ten digits with separators, US social
security numbers in three groups, numeric dates, ages over 89 in common phrasings, and a number after a label such
as `MRN`, over all its groups of digits.
`spans` are `TextSpans` in the categories `CONTACT`, `DATE_TIME` and `ID` of `text.pii_spans`, each with a score.

`senselab.text.pii_patterns(...)` runs the task once. `senselab.text.PiiPatterns(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "text.pii_patterns", "inputs": {"text": "<text>"}, "params": {}, "model": null, "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `text` | `Text` | The text to search, such as the text of a transcript. Give the text itself as a string (not a path), or a PlainText. |

### Settings

Base for a task's params.

No params.

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `patterns` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[text.pii_patterns.json](text.pii_patterns.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.

### What the record of a result counts

- The result's record, under `senselab:validation`, counts: `two_categories`, spans joined to an overlapping span of another category, which names both; `PERSON_not_looked_for`, 1 for a text with words: no name is found; `LOCATION_not_looked_for`, 1 for a text with words: no place is found; `ORGANIZATION_not_looked_for`, 1 for a text with words: no organization is found; `CONDITION_not_looked_for`, 1 for a text with words: no health condition is found; `OTHER_not_looked_for`, 1 for a text with words: no other identifying detail is found.
