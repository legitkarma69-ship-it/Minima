# The Minima Library

This is the starter collection. The [catalog](catalog.csv) lists the 30 English text files in nine subjects. Each row gives the file path, intended training mode and eventual budget in decimal MB. The first milestone is 5 MB across the collection. The long-term target is 300 MB. Measure actual sampled tokens by source when comparing runs.

## Using the collection

The library is separate from the default data folder. Nothing here is automatically selected. This collection is a small pilot for testing imports and behavior. Its subject proportions are provisional.

## Eleventh expansion toward V0.1

The 30 text files now contain 963,799 UTF-8 bytes with LF line endings, about 19.3% of the first 5 MB milestone. This reading-only installment adds 17 complete original works (24,154 words, 123,630 bytes including separators) across five existing sources, bringing the source register to 172 records. The 3,280 supervised questions and their groups are unchanged. The catalog budgets are long-term targets; the collection remains a pilot.

The new material comprises eight extended dialogues, three contemporary stories, one mystery, three literary stories and two comic pieces. Several are over 2,000 words. They use sustained narrative, speaker continuity, natural disagreements, implied intentions and different literary voices instead of adding near-duplicate short exercises. Titles include *Lot Forty*, *The House of the White Flag*, *The Short Season* and *Twenty Eight Girls in White*.

The tenth expansion added 104 original reading pieces and 840 supervised exchanges across all nine subjects. Its exercise breakdown remains below for reference.

### Reading material

The tenth expansion included 24 poems, 14 extended conversations and 24 short explanations. In *The Sound Between Stations*, a family sorts through the recordings of a radio station after it closes. *A Seat Upon the Committee* tells the story of two benches in a more classical comic voice. The shorter stories include *The Late Game*, in which a boy shows his mother how he meant a basketball game to end.

For a reproducible base-training split, run these commands from the repository root with a fresh output filename.

```sh
python MinimaCorpus/check.py
python MinimaCorpus/prepare_pretraining.py runs/research/library-11/prose.txt
```

Select the resulting **prose.txt alone** for tokenizer fitting and base training. The helper combines the 12 reading files and writes the engine's MINIMA1 text header. Leave the file and its line endings unchanged. The native reader skips the header, fits the tokenizer on 390,876 training bytes and reserves 20,282 bytes (4.93%) for validation. The output adds a final blank separator to each source. Combining sources makes them a single input for sampling, so per-file mixing weights no longer apply.

The [holdout list](pretraining_holdout.csv) reserves 18 complete works, including the unchanged 17 from version ten and *The Last Stop Before Home*. Every reading file contributes to both partitions. Only the prepared output uses this list. Directly loading the 12 files can cut through a story, and the general document preparation tool can reserve an entire subject file. A checkpoint or tokenizer that has seen the reserved works cannot give an independent result on them.

Use a single blank-line-delimited block for each holdout work. Its SHA-256 covers the UTF-8 text with LF line endings, excluding the trailing newlines. The helper rejects missing, altered or repeated blocks. Revisit the proportion as the collection grows. Keep related works together, including Margaret and Esther's letters, the three Aesop selections, and *The Other Column* with Sal and Mo's ferry story. When making other splits, also keep the scenes of *Number Seventeen* and *Twelve Feet of Blue* together within each story.

### Supervised exercises

The 18 supervised files contain 3,280 unique questions, including the previous Minima-English-1000 collection. Avoid loading that standalone file alongside these texts. Use **Fine-tune a copy** with the files marked **sft** in the catalog.

| Exercises added in version ten | Exchanges |
| --- | ---: |
| Listening, everyday conversation and speaker intent | 160 |
| Philosophy and everyday ethical decisions | 80 |
| Tone, paraphrasing and editing | 96 |
| Interpreting and continuing a poetic image | 64 |
| Recall, inference, summary and changed outcomes for 24 passages | 96 |
| Swapped roles, locations and sequences of events | 224 |
| Causes, deduction, vocabulary and grammar | 120 |
| **Total** | **840** |

For instance, one speaker wants help searching for a lost notebook of songs. Another wants a friend to understand what the loss means. The role exercises ask who lent an object and who borrowed it, then swap the names and ask again. Each set stays together even when the questions appear in different files.

The [split register](split_groups.csv) assigns 3,087 prompts to 1,197 groups. The other 193 prompts use the ordinary opening-message split. Selecting all 18 files yields 2,944 training examples and 336 validation examples. Of the 340 groups added in version ten, 299 go to training and 41 to validation. The split can change with the selection of files or the addition of groups. Keep independent exams for comparing checkpoints across library versions.

This grouping applies to assistant preparation and curriculum comparisons that include files under the repository's MinimaCorpus directory. Standalone copies elsewhere retain the standard prompt split. To register a group, use one stable group name and one row per question. Hash the question alone after messages.normalize with SHA-256 over UTF-8 bytes. Update these entries when editing the corresponding prompts. Run `python tests/library_split_test.py` to check the resulting SFT files.

### Checks and source notes

For version eleven, the batch review, inventory check, grouped split tests, pretraining export tests and batch tests passed. A disposable Linux model accepted the prepared input with a 4,096-entry vocabulary, 512-token context and 512-token training sequences, completed four base updates and passed the training, validation, persistence and generation checks. The supervised files did not change. These checks cover the input pipeline, not language or reasoning performance. Use [Conversation 20](#conversation-20) and [Evidence 18](#evidence-18) to assess behavior separately.

The first borrowed passages come from [George Fyler Townsend’s translation of Aesop](https://www.gutenberg.org/ebooks/21). The fables file contains a short classical ending and two modern retellings. Keep the three selections together when assigning works to splits. The checker requires an edition and reuse basis for registered passages, a URL for adaptations and excerpts, and one matching opening line per record. It cannot verify permission or the accuracy of an adaptation.

The checker rejects duplicate supervised prompts and full-line matches with Evidence 18, Conversation 20, the Ask 100 bank, short-answer diagnostics, logic core and behavioral probes generated with seed 2026. It normalizes case and whitespace. It also reports answer diversity and repetition. Paraphrases, embedded passages and other seeds still need separate review.

* In the **pretrain** sources, keep each work together and separate independent works with a blank line. Extended dialogues use continuous prose so later turns can refer to earlier ones.
* For **Fine-tune a copy**, select only files marked **sft**. Each example has one Human line and one Assistant line separated from the next example by a blank line. Put all required context in the question. The text reader treats each pair independently. Keep deliberate grammatical mistakes on the Human side.
* Keep evaluation questions and correction logs outside this directory. Reserve entire works and related variants together before preparing experiments. The built-in prompt split alone cannot detect related passages.
* Run `python MinimaCorpus/check.py` from the repository root to check the inventory and exercise the project's fine-tuning reader. The check exercises both prepared formats in a temporary directory and leaves your model untouched. Run `python tests/library_pretrain_test.py` to check source coverage, Windows line endings and refusal to overwrite existing output.

## Growing the collection

The passages added in the eleventh expansion are original AI-written examples. Keep the literary fiction sample in its classical voice. For future book selections, record each edition and its reuse basis in [sources.csv](sources.csv) before adding text. Choose public-domain editions or material with appropriate permission. Check translations separately. Keep required attribution with the collection.

Use a stable work ID for all excerpts from one book. Record the chapter or passage, source URL, target file, opening words and treatment for each selection. Use **classical** for a passage retaining the edition's language, **modernized** for a light adaptation, or **original** for newly written material. When modernizing, preserve the speaker, events and imagery. Note meaningful edits. Keep editorial labels outside the training files.

Keep alternate versions of the same passage together in one split. Prefer different passages for different voices to limit repetition. Review each addition for factual accuracy, coherence, near duplicates and overlap with evaluation material. The inventory check does not judge these properties.

## Reviewing a new batch

Keep a draft outside MinimaCorpus. Mirror the catalog paths inside it, for example `draft/02_Narrative/simple_stories.txt`. Include only new text. Put a blank line between works. Use UTF-8 and keep each dialogue message on one line.

* For each new literary or poetry work, include a row in the draft's `sources.csv` with the same header as the library register. The tool checks for a source record per submitted literary or poetry pretraining file. Review that each work is credited individually.
* For related questions, include a draft `groups.csv` with the header `group,prompt`. Each row names a stable group and the exact new question without its Human prefix. Use CSV quoting for commas. The tool calculates the hashes. Reusing an existing group name joins that group.
* The tool stages a full copy of the collection and checks it with the project reader. Allow space for that copy, the temporary SFT file and the patch. It rejects repeated prose blocks after normalizing whitespace and case. Partial overlap, subtle paraphrases, factual accuracy and permissions still need editorial review.

From the repository root, give the patch a fresh filename.

```sh
python MinimaCorpus/review_batch.py draft additions.patch
git apply --stat additions.patch
git apply --check additions.patch
```

Read the patch and check the source and group assignments. To accept a reviewed batch, use `git apply additions.patch`, then run `python MinimaCorpus/check.py` and `python tests/library_split_test.py`. Run `python tests/library_batch_test.py` to test the review workflow itself.

## Conversation 20

[Conversation 20](../data/evaluation/conversation20.jsonl) is a separate English exam with four cases each for implication, clarification, correction, evidence and support. Keep the prompts and reference answers out of training and correction batches. This tests responses to self-contained situations. Each case starts with an empty chat history.

From the repository root, point the evaluator at a checkpoint folder and use a fresh output filename for each model. The default executable is x64/Release/Minima.exe.

```sh
python tools/evaluate_logic.py --checkpoint-dir checkpoints --dataset data/evaluation/conversation20.jsonl --output conversation-baseline.jsonl
```

Score replies manually against the scoring notes. Award one point for meeting the stated criterion without contradiction and zero otherwise. Accept natural paraphrases. Record each section out of four and the total out of 20. Report unavailable responses separately and rerun incomplete comparisons. A usable response means generation succeeded. Review the content before awarding points.

## Evidence 18

[Evidence 18](../data/evaluation/evidence18.jsonl) tests whether a reply follows the facts even when the speaker sounds confident. Each of six claims appears with three different sets of facts. Each prompt starts a fresh conversation. Keep the exam out of training and correction batches.

Run this command from the repository root. Use the same exam and decoding settings for both checkpoints, with a separate output path for each.

```sh
python tools/evaluate_logic.py --checkpoint-dir checkpoints --dataset data/evaluation/evidence18.jsonl --output evidence-baseline.jsonl
```

Review the responses using the scoring notes. Award one point for a correct conclusion with a sufficient reason. Accept natural paraphrases. Give zero for unsupported guesses, contradictions or unrelated replies. Report missing generations separately and rerun incomplete comparisons.

Record the total out of 18 and the number of complete groups out of six. A group earns credit only when all three replies with the same number (for example E01a, E01b and E01c) earn a point. Also record the scores out of six for supported, contradicted and undetermined claims. This makes it easier to spot a model that always agrees, always objects or always asks for more information.
