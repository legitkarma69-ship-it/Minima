# The Minima Library

This is the starter collection. The [catalog](catalog.csv) lists the 30 English text files in nine subjects. Each row gives the file path, intended training mode and eventual budget in decimal MB. The first milestone is 5 MB across the collection. The long-term target is 300 MB. Measure actual sampled tokens by source when comparing runs.

## Using the collection

The library is separate from the default data folder. Nothing here is automatically selected. The initial examples are for reviewing the format and testing imports. They are too few to train a model or estimate quality.

The starter files passed an isolated import and training smoke test with a 280-token vocabulary, maximum context 512 and sequence length 8. At 32 tokens the validation partitions were too small. Expand the texts before using normal training presets. Keep your existing settings and checkpoint for real runs.

* For base training, select the files marked **pretrain**. Keep each work together and separate independent works with a blank line. Extended dialogues use continuous prose so later turns can refer to earlier ones.
* For **Fine-tune a copy**, select only files marked **sft**. Each example has one Human line and one Assistant line separated from the next example by a blank line. Put all required context in the question. The text reader treats each pair independently. Keep deliberate grammatical mistakes on the Human side.
* Keep evaluation questions and correction logs outside this directory. Reserve entire works and related variants together before preparing experiments. The built-in prompt split alone cannot detect related passages.
* Run `python MinimaCorpus/check.py` from the repository root to check the inventory and exercise the project's fine-tuning reader. The check uses a temporary file and leaves your model untouched.

## Growing the collection

These starter passages are original AI-written examples. Keep the literary fiction sample in its classical voice. For future book selections, record each edition and its reuse basis in [sources.csv](sources.csv) before adding text. Choose public-domain editions or material with appropriate permission. Check translations separately. Keep required attribution with the collection.

Use a stable work ID for all excerpts from one book. Record the chapter or passage, source URL, target file, opening words and treatment for each selection. Use **classical** for a passage retaining the edition's language, **modernized** for a light adaptation, or **original** for newly written material. When modernizing, preserve the speaker, events and imagery. Note meaningful edits. Keep editorial labels outside the training files.

Keep alternate versions of the same passage together in one split. Prefer different passages for different voices to limit repetition. Review each addition for factual accuracy, coherence, near duplicates and overlap with evaluation material. The inventory check does not judge these properties.
