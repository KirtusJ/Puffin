# Adversarial review of the language model

## External teacher, explicit witnesses and checkpoint comparison

The [decision record](transformer/LINK_PLAN.md) separates three questions. The training arms were specified before scoring. The smoothing, within-label shuffle and balanced sample were subsequent challenges. No single score authorizes changing the shipped model.

* **Probability estimates.** [The main contrast](transformer/LINKS.md) cleared its two lower-endpoint tests. A competing explanation was uniform label smoothing. A matched-entropy control did worse. Shuffling within the correct class also weakened the gain. Neither contrast identifies the cue learned. The smaller model still lost to a recency control and regressed on ordinary text. Span remains the default. The independent balanced sample reuses the source and selection rules, so it does not represent a new domain.
* **Observation and truth.** [The signed-report task](transformer/WITNESS.md) tests the presence of each polarity. A second diagonal could give away the answer on the matched quartets. An all-input inequality on the fitted table and independent row checks address that shortcut. The tests also exposed a six-bit truncation hazard. Both structured readers reject ID 64. Tests of [binary execution](integrations/emperor/evidence/) cover resource exhaustion and invalid suffixes. Neither successful execution nor an exact existential predicate establishes the truth of a report.
* **Model inspection.** [The comparison tests](gui/test_network.py) require the observer to preserve logits exactly on selected short, arbitrary-byte and full-capacity inputs. They check the residual sum and attention normalization, suppress stale checkpoint scores and replay the saved view. A display can show high attention on an irrelevant token. Causal attribution requires a separate intervention.

These checks run in the host environment. They share source code and hardware with parts of the experiments. The [CPU probe](transformer/CPU_PROBE.md) is a local timing study. Neither independent hardware replication nor a CUDA test is claimed.

## Ownership, interfaces and local distillation

[Scope and decisions](transformer/TRIAL.md) · [ownership reconstruction and model trials](transformer/RECALL.md) · [two-block pilot](transformer/DISTILLATION.md) · [Emperor checks](integrations/emperor/) · [device checks](transformer/DEVICES.md)

The second focused review used the published Span stream. The proposed inference from better recurrence prediction to reliable ownership tracking failed its matched reversal tests. The strongest competing explanation is limited elicitation. A control with only one owner also failed, so the tests cannot locate a specific memory mechanism. In a separate decoder trained on synthetic recall, moving cues by one position defeated performance that returned two positions later. This finding concerns that training intervention.

A smaller student improved on its matched hard-label control for two training orders. Neither a stronger writer nor reliable semantic tracking follows. The original Span remains the published CPU baseline. The smaller model is available separately for reproducing the comparison.

The software decision requires offline execution from a clean package, reproducible model identity across CLI and desktop, rejection of unsupported devices and failed budgets, and visible failure evidence. The optional CUDA path needs separate hardware validation. A first Emperor finalizer had the right state and returned the wrong register. The regression test checks both observers. Ordered corpus checks are necessary because the target sum survives compensating data errors.

**Evidence boundary.** Reviewers advised on data provenance, controls and script construction. The project ran the checks locally. Model opinions do not count as independent hardware replays, calibrated human ratings or certification.

## Question and scope

This focused review uses [ACR Core 1.0](https://github.com/KirtusJ/acr-protocol) for the model and the accompanying software changes. Its subject is the [original source snapshot](https://github.com/KirtusJ/Puffin/tree/94016ed21eeaefb9426e05fb23acf625e79a61ba) and the direct pretraining experiments defined in [CONTEXT.md](transformer/CONTEXT.md) and [DURATION.md](transformer/DURATION.md). The key question is whether the decoder sustains a coherent passage using its learned parameters. A beautiful interface, a successful compression benchmark or a correct emulator does not establish that claim.

The method separates implementation agreement, causal prediction, free continuation and transfer. The [measurement record](transformer/RESULTS.md) gives the decisions for these claims. All scoring samples keep the first draws. No inference-time scenes, name binding, grammar filters or selection of the best completion are allowed.

## What survives independent checking

| Claim under review | Check and disposition |
| --- | --- |
| The base training windows often omit both boundaries | Supported. The prepared array has 1,718 starts and 1,703 end labels in 55,606 rows. The opening-biased follow-up has 9,316 starts and 219 end labels in 12,288 rows. |
| The historical evaluation censors stories | Supported. All 128 main, 32 diagnostic and 64 paired records stopped at four punctuation marks. Those 224 records include reused prompts. They do not supply 224 independent trials. Two diagnostic prefixes end at “Mr.”. The old rule could also stop before a closing quotation mark. |
| Both scorers returned exactly 110 for 11 base outputs in the paired panel | Refuted. [The joint table](transformer/evidence/paired.json) contains ten such pairs plus one 110/111 disagreement. Eleven is the count for passing both grammar and continuity without jointly passing progression. |
| The stop rule explains the entire coherence failure | Unsupported. A separate reader assessment without punctuation stopping found contradictions, lost referents and looping. Exact changes in scores across the two panels are incomparable because sampling, training, rubric and prompt cohorts differ. |
| Quote variants waste vocabulary | Unresolved. Normalization of a duplicate key is separate from altering source bytes. Keep the learned merges and preserve punctuation. A tokenizer comparison would need retraining. |
| Scores show the model beats other TinyStories implementations | Incomparable. Standardize preprocessing, prompts, document splits, context and byte denominator first. [The Amharic experiment](https://huggingface.co/luel/amharic-tinystories-1M-scratch) counts introductions of new names. This differs from semantic inconsistency. |
| Higher predictive accuracy by itself proves sustained coherence | Refuted as an acceptance rule. Distant context can help through topic cues or literal recurrence. [O’Connor and Andreas](https://aclanthology.org/2021.acl-long.70/) motivate changing content separately from order. |
| Automated ratings replace human assessment | Unresolved. The new panel uses single-item calls, masked model identity, different presentation orders and brief evidence notes. No human calibration was performed. See [Zheng et al.](https://arxiv.org/abs/2306.05685) for limitations of model-based judging. |

## Companion software

* The guided program takes an oracle topic extracted from a whole document for its action evaluation. Its [3.9986 bits per action](workshop/paragraph/evidence/test.json) versus 4.0089 for an action lookup does not measure causal text prediction. Its weaker score on 260 unseen triples is a warning. It does not establish a mechanism of overfitting.
* The guided readability comparison was 31/32 with trained choices and 32/32 with uniform **action** choices. The historical comparison kept the learned modifier distribution. Reproduction now names that control explicitly. The separate fully uniform option includes modifiers. Negative, oversized and non-integer topic indices are rejected. [Tests](workshop/tests/workshop.py) cover 1,024 paired requests.
* The claimed button overlap is refuted for the shipped atlas. Face 3 advances W by 28 pixels and any supported glyph by at most 30. Even including ink, cursor and selection, the exclusive right edge is bounded by 1,507, before the button at 1,588. Leading zeros in a positive one-to-four-digit decimal seed are valid.
* The phrase filter rejected short prepositional openings. It now looks past the last preposition, optional determiner and object before checking for a subject. [Regression checks](workshop/tests/bounds.py) include nested phrases. This remains a heuristic.
* The compression reference reader now requires ordinary files and caps input separately from the expanded output limit. It may reject large, unusually expanded inputs. File checks assume a stable local filesystem. The older compression experiments retain their own [benchmark conditions](workshop/lm/RESULTS.md). No new full-corpus compression run or universal safety assessment is implied.
* Loading a cached paired evaluation slice no longer writes it back. All transformer corpus reads and the legacy rubric have independent source files. The model package can run with the workshop absent.

## Model selection

The [acceptance rule](transformer/DURATION.md) required all three conditions for promotion. Additional pretraining passed the two predictive checks but failed the joint continuity count. The [executable decision](transformer/test_release.py) preserves that outcome. A claim of consistent coherent writing fails on both models. A further [recurrence challenge](transformer/RECURRENCE.md) and [parallel-language audit](transformer/TRANSFER.md) are exploratory. Neither changed the rule.

A steep drop in prediction quality on non-ASCII single bytes does not identify the optimizer as the cause. An isolated story error does not identify a hard limit on parameter count. No reader feedback, rating tables or hand-authored example structures are part of the pretrained decoder. The audit is an external practice. The model exposes exact inputs, model identity, predictions and a rolling context comparison so a reader can challenge individual results.

## Evidence limits

An archived digest detects a changed byte relative to a trusted copy. It cannot authenticate a replacement package. The PyTorch and NumPy readers share the model definition and training sources. The two automated readers see the same samples. Guest and host rendering share implementation and hardware. These checks answer different questions and cannot be counted as independent replications of language ability. External publications are methodological context. No systematic corrections or retraction search was performed.
