# Coming from senselab 1.x

senselab 2.x is a new package: every task is declared with typed inputs and outputs, models are pinned to a
commit, and results are cached by content. Not every 1.x audio capability exists in 2.x yet. The tables below
list each one with its 2.x counterpart and a status: **same** (the same model and behaviour), **renamed or
merged** (another name, or a combination of tasks), **partial** (some backends or options are missing),
**planned** (no counterpart yet; work is scheduled), **not planned yet** and **dropped**. A 2.x name without a link,
such as audio.separate, is a planned task that does not exist yet.

<!-- generated: from_1x -->

In 1.x a task was a function over `Audio` objects, such as `transcribe_audios(audios, model)`. In 2.x every task is
called the same way, on a file or an object, with params by keyword:

```python
import senselab as sl

transcript = sl.audio.speech_to_text("interview.wav").outputs["transcript"]
```
