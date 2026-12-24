# The Minima Library

This is the starter collection. The [catalog](catalog.csv) lists the 30 English text files in nine subjects. Each row gives the file path, intended training mode and eventual budget in decimal MB. The first milestone is 5 MB across the collection. The long-term target is 300 MB. Measure actual sampled tokens by source when comparing runs.

## Using the collection

The library is separate from the default data folder. Nothing here is automatically selected. This collection is a small pilot for testing imports and behavior. Its subject proportions are provisional.

## Ninth expansion toward V0.1

The ninth expansion brings the collection to 569,864 UTF-8 bytes with LF line endings. All 12 pretraining files were accepted together with a 280-token vocabulary, maximum context 512 and sequence length 128 on a disposable model. Larger vocabularies or longer sequences may still leave too little validation text. Check the engine log for skipped sources.

The 18 supervised files contain 2,440 questions including the previous Minima-English-1000 collection. Avoid loading that standalone file alongside these texts. Some exercises deliberately vary just one detail. Similar questions can cross the automatic validation split, so use independent tests to assess transfer. Sample sizes by subject vary substantially. Keep the pilot separate from production runs.

This installment adds 180 supervised examples. Each of 20 claims appears with three different sets of facts. One version supports the speaker, one contradicts the speaker and one leaves the question open. Another 20 pairs place a question with a mistaken or unproven premise alongside an answerable question about the same facts. Sixteen pairs ask when new evidence warrants a change of mind. The last 24 pairs explore a literary word in context and ask for its use in a fresh scene.

In *Number Seventeen*, a witness tries to remember the last time he saw a missing silver boat. In *Twelve Feet of Blue*, a reporter follows a trail of paint on a first assignment. Keep each story's scenes together when making document-level splits. Also keep the previous installment's *The Other Column* together with Sal and Mo's ferry story from contemporary_stories.txt.

The [split register](split_groups.csv) assigns 2,247 prompts to 857 groups. The other 193 prompts use the ordinary opening-message split. Selecting all 18 supervised files gives 2,186 training examples and 254 validation examples. Six of the new groups (15 examples) are in validation, including just three claim groups. Use the independent [Evidence 18](#evidence-18) exam to compare how checkpoints handle changed evidence.

This grouping applies to assistant preparation and curriculum comparisons that include files under the repository's MinimaCorpus directory. Standalone copies elsewhere retain the standard prompt split. To register a group, use one stable group name and one row per question. Hash the question alone after messages.normalize with SHA-256 over UTF-8 bytes. Update these entries when editing the corresponding prompts. Run `python tests/library_split_test.py` to check the resulting SFT files.

The second installment added 480 supervised examples. Forty words occur in two senses apiece. Verb exercises use controlled changes in tense, agreement and question form. Twenty everyday situations each support three requests. The grammar exercises are intentionally concentrated in this pilot. Do not use these file proportions as final sampling weights.

The first borrowed passages come from [George Fyler Townsend’s translation of Aesop](https://www.gutenberg.org/ebooks/21). The fables file contains a short classical ending and two modern retellings. Keep the three selections together when assigning works to splits. The checker requires an edition and reuse basis for registered passages, a URL for adaptations and excerpts, and one matching opening line per record. It cannot verify permission or the accuracy of an adaptation.

The checker rejects duplicate supervised prompts and full-line matches with Evidence 18, Conversation 20, the Ask 100 bank, short-answer diagnostics, logic core and behavioral probes generated with seed 2026. It normalizes case and whitespace. It also reports answer diversity and repetition. Paraphrases, embedded passages and other seeds still need separate review.

* For base training, select the files marked **pretrain**. Keep each work together and separate independent works with a blank line. Extended dialogues use continuous prose so later turns can refer to earlier ones.
* For **Fine-tune a copy**, select only files marked **sft**. Each example has one Human line and one Assistant line separated from the next example by a blank line. Put all required context in the question. The text reader treats each pair independently. Keep deliberate grammatical mistakes on the Human side.
* Keep evaluation questions and correction logs outside this directory. Reserve entire works and related variants together before preparing experiments. The built-in prompt split alone cannot detect related passages.
* Run `python MinimaCorpus/check.py` from the repository root to check the inventory and exercise the project's fine-tuning reader. The check uses a temporary file and leaves your model untouched.

## Growing the collection

These starter passages are original AI-written examples. Keep the literary fiction sample in its classical voice. For future book selections, record each edition and its reuse basis in [sources.csv](sources.csv) before adding text. Choose public-domain editions or material with appropriate permission. Check translations separately. Keep required attribution with the collection.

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
