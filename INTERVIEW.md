# Interview prep: document intelligence platform

### Q1. Walk me through the architecture in 90 seconds.

Two halves that never import each other and meet at a shared index format. The build half turns markdown or page images into chunks,
attaches an access rule to every chunk, and writes a numbered index version that is never edited. The question
half signs the user in, looks up their groups on the server, works out which chunks they may read, and only
then ranks. A nightly job builds a new version beside the live one, runs a leak audit and a recall check on
it, and makes it live only if both pass.

### Q2. Why filter before ranking instead of dropping forbidden results afterwards?

Three reasons. Dropping results afterwards leaves short lists: on my grid, more than half of the user and
question pairs that had something to find came back with fewer than ten results only for that reason. A bug in
the late filter shows a forbidden passage directly, while here it never enters the candidate set, which is
what the audit checks. And hidden text can still shape the order.

### Q3. You excluded forbidden chunks and the audit passed. What was still leaking?

Word rarity. BM25 gives rare words more weight, and I counted rarity over every chunk. The attack:
ask for two passages you may read and repeat one query word until they swap places. The number of repeats needed
shows how many hidden chunks hold the word. Now rarity is counted per query over the chunks that user may
read, and average length is a constant. The test builds two indexes that differ only in hidden text and
requires the same results, order and scores.

Then time. The scoring looked words up over every chunk and cut the hidden ones afterwards, so it ran longer the
more hidden chunks held the word. It now cuts first. I fixed that function and did not measure whole requests.

### Q4. How do you score retrieval on a page that OCR has garbled?

By position, never by text. I render each document myself, so I know which characters each line came from. After
OCR I undo the known rotation and scaling, and give each recognised line the source range of the line it sits
on. The evidence is a source range too, so "did we find it" is an overlap of ranges. If I matched text
instead, the worst pages would drop out of the test and OCR would look better than it is.

### Q5. What nearly made the study wrong?

Two faults that looked like results. A page line starting with `# ` was parsed as a heading and its paragraph
vanished, so losing the `#` to bad OCR would have helped. And paragraph breaks were judged against the
detector's box height, which grows on a poor scan, so paragraphs merged although every line had been read. A
review pass before the freeze caught the first. I caught the second by comparing paragraph counts between conditions.
Both were fixed before any test question was scored.

### Q6. What is the weakest part, and what breaks first under load?

Access rules are compared chunk by chunk in Python on each query. That is fine for 22,789 chunks and not for
two million: I would store a bitmap per group. The weakest claim is the scans, which are simulated damage on
rendered pages, one corpus and one OCR engine.

### Q7. Someone's access is removed while an answer is being written. What happens?

Before anything is returned, the account and the restrictions are read again. If they changed, the question
runs once more from the start. If they changed again, the user is asked to retry. If the restrictions file is
missing or broken, nobody gets results, because the other choice hands withdrawn documents back.

### Q8. What did the scan study find, and what did you get wrong?

Medium damage, about 8 % of characters wrong in the typical document, cut recall@5 from 0.739 to 0.463. Clean and
light scans cost about 5 points, and for clean scans the interval touches zero. I had also guessed that losing headings and markup would hurt more than
misreading on a clean scan, and that lexical search would suffer more than dense search. Neither difference
could be told from zero, which means this data cannot settle them, not that they are equal. The plan and the pass
rules were committed before any score existed, and the test questions were scored once.

### Q9. Does scanning hurt extraction more than search?

I cannot say, and I would not trust my own headline number. F1 fell from 0.681 to 0.364, but one section holds 14 of
the 51 labelled settings. Without it the fall is 0.540 to 0.462, and the answer to the question changes sign.
The interval said so already: it runs from −0.72 to +0.43. Next time I would choose sections so that no single one
can decide the result.
