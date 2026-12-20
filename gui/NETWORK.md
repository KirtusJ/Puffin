# Puffin network map

Run `python puffin_gui.py --map` to start the map directly, or run `python puffin_gui.py` and choose **Network map**. You need Python 3.11 or later with Tk and NumPy. The map runs locally on NumPy CPU even if the main window uses another device. It reads the installed checkpoints and makes no network requests.

![Puffin network map with Span and a two-block student](network-wide.png)

## Compare two checkpoints

1. Open the map with a prefix in the main window, or leave that window empty to try **The little bird flew over the**. The map edits a separate copy. Clear its prompt to inspect only the start token.
2. Choose A and B. The menus list locally installed checkpoints. **Swap** exchanges both selections and their chosen blocks. **Details** shows the weight file digests in selectable fields.
3. Select a block in either forward path. The panels have independent depths and selections. Equal block or head numbers do not imply matching functions, especially across models with different depths.
4. Hover over a colored cell to inspect the same head number and source position on each side. Click to keep a selection. With the map focused, arrow keys move between heads and positions, **Home** and **End** jump to the first and last positions, and **A** or **B** cycles through that panel’s blocks.
5. Hover over a next-token prediction to see both probabilities and the A minus B difference in the footer. The map highlights the matching token in the other list if it ranks in the top five there. Short windows scroll both panels together.

Both runs update after edits. **Ctrl+Enter** refreshes immediately. Use **Show hex** for arbitrary bytes. The limit is 4,096 bytes and the smaller context minus one start token. With the 256-position models this leaves 255 prompt tokens. Invalid inputs clear the old comparison.

For the [continuation experiment](../transformer/PAIRS.md), choose **Pair · ordinary** and **Pair · reciprocal**. Each starts from Span and trains on exactly the same paired documents in order 31. The map shows how attention and predictions differ on your prefix. The study reports all three orders. More weight on the opening alone cannot establish better writing.

For the [essay experiment](../transformer/LONGFORM.md), compare **Long · 1024** with **Local · 4×256**. Both accept up to 1,023 prompt tokens. Local resets attention at absolute indices 256, 512 and 768, counting the start token as index zero. After each reset, earlier indices have exactly zero attention. Long and Local have different learned weights. For a separate [training experiment](../transformer/LESSONS.md), compare either Lesson model against Span.

## Read the map

**Forward path.** The token and position embeddings are added. Each block adds an attention update from four heads, then a feed-forward (MLP) update. The diagram shows the root mean square (RMS) of the resulting hidden vector after the embedding sum and after each block, at the last position. The four dots depict parallel heads. Final normalization feeds a projection using the same token embedding weights, with 1,280 output logits. The selected block shows RMS over all its learned weights alongside the last-position input, attention update, MLP update and output. RMS values are magnitudes and do not add like the vectors.

**Attention.** Each row shows one head’s weights for the last query over all source positions, including itself. The readout gives the head, query → source, zero-based source position and percentage. Position 0 is the start token. A visible `␣` represents a space. Long prompts use position labels. If Σ appears, color encodes the total attention in each group of that many adjacent tokens. The last group may be shorter. The cursor always reports a single weight. Use the arrow keys to visit every token even on a narrow display. Each row sums to one before rounding. Both maps use the same square-root color scale, with darker cells representing larger weights. On a new prompt the initial selection is a maximum-weight position in A’s selected head. Attention alone cannot establish what caused a prediction.

**Next token.** Each side ranks its five highest probabilities from the softmax over all logits, including special tokens, before generation filters or sampling. Both bar charts scale to the largest probability across the two lists. The signed differences compare the same token in percentage points (pp), even if it ranks outside the other top five. For example, 25% on A and 16% on B gives +9 pp on A and −9 pp on B. Jensen–Shannon (JS) divergence compares the full distributions in bits. Zero indicates identical distributions. A larger difference on one prompt does not establish better performance.

## Verify

Run `python -m unittest gui.test_gui gui.test_network` from the repository root on a desktop with Tk support. To embed the viewer in an existing Tk application, call `gui.network.open_network(root, prompt=b"Your prefix")`. It returns a nonmodal Tk top-level window and uses the caller’s event loop.

## Compare test results

**Details** shows recorded tests for Span, the initial distilled student and six Links runs. The name-loss and two-choice rows refer to 768 selected passages. The top-one row asks whether the observed name beats all 1,279 other tokens. The balanced row uses 384 separate passages balanced for recency and name order. Text cost covers 512 untargeted passages. Arrows show the preferred direction. These aggregate tests do not depend on your current prompt.

![Recorded results next to the matching weight hashes](network-details.png)

A dash indicates a missing or incompatible record. The comparison omits the table when neither checkpoint matches. These are shipped measurements. Local hashes check consistency, not authenticity.

## Keep an iteration record

Choose **Details → Save comparison**. This writes a local JSON snapshot of both forward passes as they were when Details opened. The exact prompt is present as recoverable hexadecimal, so keep private prompts private. The file also holds both hashes, token IDs, tokenizer hash, NumPy version, all last-query attention rows, block summaries and both unrounded 1,280-way probability vectors. No prompt logging runs in the background.

For a baseline series, fix the left checkpoint, replay exactly the same prompt, and change only the right checkpoint. Compare hashes and token IDs first. A change of tokenizer invalidates the token-level comparison. A changed input invalidates attribution of a difference to the weights. The [Links experiment](../transformer/LINKS.md) includes four planned runs, two follow-up controls and the shared starting point. A single prompt can expose a regression but cannot establish generalization.
