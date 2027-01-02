# What emotion or affect is expressed?

Scores for categorical emotion labels from a speech emotion model, window by window, and the top labels per window; from a transcript's words, sentiment or emotion scores and a signed valence; from a face in a video, emotions, valence, arousal and action units; from how a voice sounds, valence, arousal, and dominance. Voice measures such as pitch and loudness variability are under the voice question.

## Tasks

| Task | What it gives |
|---|---|
| [`audio.classify`](../../tasks/audio.classify.html) | A score per label of the model, window by window: sound events for AudioSet models, emotion categories for the emotion model. |
| [`labels.membership`](../../tasks/labels.membership.html) | The top labels of each window or span, from a classifier's scores. |
| [`audio.vocal_affect`](../../tasks/audio.vocal_affect.html) | How the voice sounds, window by window: `valence` (0 very negative, 1 very positive), `arousal` (0 very calm, 1 very active), and `dominance` (0 very weak, 1 very strong), as the model learned them from raters' averages. |
| [`video.face_landmarks`](../../tasks/video.face_landmarks.html) | Head pose and position, iris offset, mouth opening, movement and 52 expression scores of each face in each tile, with the number of faces the model could find (`n_faces`). |
| [`video.facial_affect`](../../tasks/video.facial_affect.html) | Emotions, valence, and arousal of each face in each tile, with the number of faces found (`n_faces`). |
| [`text.classify`](../../tasks/text.classify.html) | A probability for each of the model's labels (sentiment or emotion) over the text, summing to one. |
| [`text.valence`](../../tasks/text.valence.html) | The positive score less the negative score of each scored span of a text. |

Also useful here: [`signal.synchrony`](../../tasks/signal.synchrony.html).

## Example

_A worked example on a public recording is being prepared._