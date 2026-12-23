# The Minima Library

This is the starter collection. The [catalog](catalog.csv) lists the 30 English text files in nine subjects. Each row gives the file path, intended training mode and eventual budget in decimal MB. The first milestone is 5 MB across the collection. The long-term target is 300 MB. Measure actual sampled tokens by source when comparing runs.

## Using the collection

The library is separate from the default data folder. Nothing here is automatically selected. This collection is a small pilot for testing imports and behavior. Its subject proportions are provisional.

## Fourth expansion toward V0.1

The fourth expansion brings the collection to 306,512 UTF-8 bytes with LF line endings. All 12 pretraining files were accepted together with a 280-token vocabulary, maximum context 512 and sequence length 32 on a disposable model. Larger vocabularies or longer sequences may still leave too little validation text. Check the engine log for skipped sources.

The 18 supervised files contain 1,792 questions including the previous Minima-English-1000 collection. Avoid loading that standalone file alongside these texts. Some exercises deliberately vary just one detail. Similar questions can cross the automatic validation split, so use independent tests to assess transfer. Sample sizes by subject vary substantially. Keep the pilot separate from production runs.

This installment adds 24 everyday replies, 24 paired decisions and 12 short literary passages with three questions each. The prose includes extended conversations, first-person accounts, stories and descriptions. The [split register](split_groups.csv) now assigns 1,673 prompts to 580 groups, including earlier stories, shared vocabulary, grammatical variations and contrasting questions. The other 119 prompts use the ordinary opening-message split. Groups vary in size, so holding out a tenth of groups can give slightly more or fewer than a tenth of the examples.

Selecting all 18 supervised files gives 1,611 training examples and 181 validation examples. The validation set has changed since the third expansion. Evaluate earlier checkpoints again on the same held-out material before comparing scores.

This grouping applies to assistant preparation and curriculum comparisons that include files under the repository's MinimaCorpus directory. Standalone copies elsewhere retain the standard prompt split. To register a group, use one stable group name and one row per question. Hash the question alone after messages.normalize with SHA-256 over UTF-8 bytes. Update these entries when editing the corresponding prompts. Run `python tests/library_split_test.py` to check the resulting SFT files.

The second installment added 480 supervised examples. Forty words occur in two senses apiece. Verb exercises use controlled changes in tense, agreement and question form. Twenty everyday situations each support three requests. The grammar exercises are intentionally concentrated in this pilot. Do not use these file proportions as final sampling weights.

The first borrowed passages come from [George Fyler Townsend’s translation of Aesop](https://www.gutenberg.org/ebooks/21). The fables file contains a short classical ending and two modern retellings. Keep the three selections together when assigning works to splits. The checker requires an edition and reuse basis for registered passages, a URL for adaptations and excerpts, and one matching opening line per record. It cannot verify permission or the accuracy of an adaptation.

The checker rejects duplicate supervised prompts and full-line matches with the Ask 100 bank, short-answer diagnostics, logic core and behavioral probes generated with seed 2026. It normalizes case and whitespace. It also reports answer diversity and repetition. Paraphrases, embedded passages and other seeds still need separate review.

* For base training, select the files marked **pretrain**. Keep each work together and separate independent works with a blank line. Extended dialogues use continuous prose so later turns can refer to earlier ones.
* For **Fine-tune a copy**, select only files marked **sft**. Each example has one Human line and one Assistant line separated from the next example by a blank line. Put all required context in the question. The text reader treats each pair independently. Keep deliberate grammatical mistakes on the Human side.
* Keep evaluation questions and correction logs outside this directory. Reserve entire works and related variants together before preparing experiments. The built-in prompt split alone cannot detect related passages.
* Run `python MinimaCorpus/check.py` from the repository root to check the inventory and exercise the project's fine-tuning reader. The check uses a temporary file and leaves your model untouched.

## Growing the collection

These starter passages are original AI-written examples. Keep the literary fiction sample in its classical voice. For future book selections, record each edition and its reuse basis in [sources.csv](sources.csv) before adding text. Choose public-domain editions or material with appropriate permission. Check translations separately. Keep required attribution with the collection.

Use a stable work ID for all excerpts from one book. Record the chapter or passage, source URL, target file, opening words and treatment for each selection. Use **classical** for a passage retaining the edition's language, **modernized** for a light adaptation, or **original** for newly written material. When modernizing, preserve the speaker, events and imagery. Note meaningful edits. Keep editorial labels outside the training files.

Keep alternate versions of the same passage together in one split. Prefer different passages for different voices to limit repetition. Review each addition for factual accuracy, coherence, near duplicates and overlap with evaluation material. The inventory check does not judge these properties.
