# Paragraph experiment

## Questions fixed before fitting

Can a small model carry a topic and the history of a story across sentence boundaries? Can an offline PCP-OS application generate a readable paragraph, starting from a topic and a name, using Emperor for model and interaction decisions? These are distinct questions. Grammar rules can produce readable English with untrained weights.

1. Measure teacher-forced prediction of the first recognized action per sentence in TinyStories V2. Estimate probabilities before looking at the next action. The topic is given side information extracted from the whole story, so this is a conditional test. The task does not predict arbitrary words.
2. Test the composed system on 16 topics and seeds 1 through 8. Each accepted request must produce at least three complete sentences with a single continuing subject or object. Preserve all failures. Compare a uniform controller on the same grammar. Use the same prompts and initial random state. Report changes in text, reuse of training spans, and distinct event paths.
3. Compare the portable arithmetic with the actual native program and an offline guest. Test the two interactive views by entering requests, correcting an error, repeating a seed, varying it, exercising invalid input and verifying output from the booted guest. Confirm that the active model and engine match the selected files.

## Data and prediction

Use the first 48,000,000 training bytes and 5,000,000 validation bytes in the [pinned source](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64). Drop boundary fragments and exact duplicates under case and whitespace normalization. Reserve a deterministic 10% of training for development. Skip at least the first 620 validation stories already within reach of sentence development. Exclude normalized training matches. Check word shingle overlap. Keep at most 16 actions, require at least four and report exclusions. Train once per setting. Tune on development data. Compare 10%, 30% and full data, shuffled order, frequency, a smoothed first-order predictor, and removing topic or recurrent state at inference. Report uncertainty by resampling whole stories. Inspect held-out transitions absent in training separately.

## Readability

Assess 128 trained paragraphs with two masked automated reviewers. Include at least 32 balanced uniform controls. Mix conditions without revealing labels. Grade complete English, internal consistency and meaningful progression separately. Score an abstention as failure. The engineering target is both reviewers accepting at least 85% for complete English and at least 75% for all three, with at least half the 128 underlying action sequences distinct. Check the worst topic and disagreements as well as totals. Use names absent from training for a binding test. Inspect where the surface grammar determines the result. No submission of ratings to training.

A passing result applies to the supported topics and grammatical forms. Even a large improvement on next-action loss cannot establish that learning increased perceived coherence. Require direct evidence for that claim. Publish negative comparisons.
