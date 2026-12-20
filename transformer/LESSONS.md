# Teacher-guided batch selection

A separate experiment connects the Span student to two external teachers. The [student](lesson.py) produces attempts, submits a menu of training examples, takes gradient steps on source text and returns blinded follow-ups. Its ordinary inference path is offline. The [earlier logits experiment](LINKS.md) evaluated a different kind of teaching.

## What crossed the boundary

* Selection. Both teachers received identical student attempts on four training prefixes. They saw 16 previews from the first window of each four-window batch, selected two essay batches and two story batches independently and explained a failure risk. The [ballot](evidence/longform/ballot.json) records the request digest, reply digests and accepted indices. Attempt IDs and batch IDs occupy separate lists. For example, the first attempt refers to row 0, while batch E0 begins at row 64.
* Updates. The two ballots selected E0, E3, S0, S5 and E3, E7, S5, S7. Repeated selections carry repeated weight. A seeded random permutation of the eight options within each genre preserves the overlap and update order. Both clones start from Span. Each sees the eight batches four times with AdamW at 0.00008, clipping at 1. Four 256-position examples per step give 32,768 target slots. Padding leaves 30,456 guided and 30,728 control targets. The arms match computation and genre schedule, with slightly different effective token counts. No critique text enters the loss, weights, executable or prompts during ordinary generation.
* Feedback. On four different training-pool openings, each teacher saw three anonymous responses, shuffled separately for each case. They could reject every response. No option was selected, filtered or rewritten before display. [Grades and orders](evidence/longform/grades.json) decode the blind preferences. The teachers gave the guided student zero passes and zero preferences. The only pass went to Span, on one story about a pencil, with disagreement about its causal continuity. [Every follow-up](evidence/longform/students.json) is available. These four prompts are diagnostic examples, outside the held-out scoring pool. Neighboring windows can share a source work.
* Separation. Teachers saw no held-out examples during batch selection or grading. The numerical tests used [separate texts](LONGFORM.md). Provider replies are untrusted data. File sizes, key uniqueness, batch ranges, counts and field types are checked. Only batch IDs control gradient exposure. Blind grades are saved separately. Hashes record identity, without establishing reviewer independence, the truth of feedback or the validity of a score.

## Results

| Mean bits/token | Span | Guided | Random | Random minus guided, paired 95% interval |
|---|---:|---:|---:|---:|
| 256 complete held-out stories | 2.9226 | 3.0268 | 3.0307 | +0.00395 [−0.00016, 0.00813] |
| First 256 tokens, 155 later Spectator essays | 8.5890 | 7.6340 | 7.5902 | −0.04384 [−0.05416, −0.03328] |
| First 256 tokens, 50 Bacon essays | 7.8477 | 7.3707 | 7.3476 | −0.02307 [−0.03587, −0.01031] |

The essay comparison is exploratory and restricted to texts of at least 1,024 tokens. Both trained clones improved essay prediction and regressed on stories. Selection failed to beat random relabeling on these essay openings. A single control draw and a single pair of lesson ballots cannot establish a general curriculum effect. See [teacher–student curriculum learning](https://arxiv.org/abs/1707.00183) for the broader problem. This pilot performs a single selection round.

## Run a lesson

From the repository root, prepare the [pinned data](LONGFORM.md) first. The full course requires Torch CPU and NumPy. Replaying archived selections is offline.

~~~sh
python transformer/long_data.py
python transformer/lesson.py replay transformer/evidence/longform/ballot.json
python transformer/candidate.py guided "One morning a bird" --tokens 120
~~~

The candidate command reads the published checkpoint. Replayed weights go to `out/direct/long/lesson`. The [network map](../gui/NETWORK.md) labels the published student **Lesson · teachers**.

For independent live review, use the four file steps below. Have each teacher read the same request file and save only its JSON reply. Never run code sent by a teacher. The request and grade files are under `out/direct/long/lesson`.

1. Run `python transformer/lesson.py request` and send `request.txt` to each teacher.
2. Run `python transformer/lesson.py fit first.json second.json` to train both clones and produce `grade.txt`.
3. Give each teacher the same `grade.txt`, with no model key or prior critique.
4. Run `python transformer/lesson.py grade first-grade.json second-grade.json`. Inspect `grades.json` and the unfiltered attempts.

The [paired session driver](lesson_session.py) supports private operator adapters and offline replay of complete sessions. A trusted Python adapter receives two positional arguments, a slot (`openai` or `fable`) and stage (`select` or `grade`). It receives UTF-8 requests on stdin and writes only the teacher's UTF-8 JSON to stdout. The operator controls the actual model, tool permissions, credentials, retention and billing. Use tool-free, fresh sessions. No API key or provider package belongs in this repository.

~~~sh
python transformer/lesson_session.py ../lesson-replay --replies ../private-record
python transformer/lesson_session.py ../new-lesson --adapter ../trusted_adapter.py
~~~

Output directories must be new. The second command authorizes four provider calls and sends excerpts. Keep outputs private. Offline replay requires `request.txt`, `grade.txt` and four files named by slot and stage such as `openai-select.json`. It checks both request byte streams before reusing replies. Reply text stays outside the repository.

## AI assistance

The recorded round used the OpenAI API and Claude Code with Fable. They independently identified register drift and unstable referents. Both also challenged the context comparison after grading. Their suggestions led to [strict suffix recomputation and crossed masking](long_cross.py). Grades are automated judgments without human calibration.
