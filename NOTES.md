# Build notes: document intelligence platform

Working notes: what broke, what I tried, why X over Y.

## Log

### 2026-12-22

**Withdrawing a document did not reach pinned versions.**
Rules were stored with each index version, so a caller who pinned `v1` kept reading a document restricted
after `v1` was built. Rules built into a version are now a starting point, and one live
`restrictions.json` narrows every version at query time. It can only narrow, never widen.

**Excluding forbidden chunks before ranking was not enough.**
No forbidden chunk reached a candidate set, and the audit said so. But BM25 weighs a word by how rare it
is, and rarity was counted over every chunk. Repeating a query word until two readable passages swapped
places gave a different swap point for 0, 1, 2, 3 or more hidden documents with that word. Hiding the
scores does not help, because the order carries the same signal. Rarity is now counted over the chunks the
caller may read, and average length is a constant. Lesson: test what the user can observe, not only what
the filter let through.

**A comment on a page became a heading.**
Recovered text went through the markdown chunker. A page line `# values.yaml` matched the heading rule, so
its whole paragraph left the index: 45 paragraphs, and 4 test questions that could only score 0. Whether it
happened depended on OCR keeping the space after `#`, so a worse scan could have scored better. Recovered
text is now packed as plain paragraphs. Found before any test number existed.

**An answer too long to repair could never be scored.**
The repair turn sends the first answer back twice. A truncated one did not fit the context window, was
recorded as a provider outage, and "rerun before scoring" gave the same overflow every time. It now counts
as a failed extraction.

**OCR took two minutes a page.**
One line of text cost 37 CPU-seconds with Paddle's oneDNN kernels and under 2 without them, same model,
same machine. A whole page took 63 without them and about 10 on ONNX Runtime with one thread. Character
error on that page: 11.3 % with Paddle, 11.6 % with ONNX Runtime, so I switched.

**The nightly job put an index live before checking it.**
It also always built `v1`, which already existed. It now builds beside the live version, runs the leak audit
and the recall gate on the new one, and promotes it only on a pass.

**A crooked scan looked like lost structure.**
Paragraph breaks were judged in box heights, and the detector pads its boxes more on a poor scan. One
development document had 28 paragraphs as text, 12 at medium damage and 2 at heavy, with every line found
and matched. The gaps between line centres had not moved, so the rule now uses the document's own line
spacing: 28 at every level. The study would have blamed OCR for it.

**One question took 28 seconds to embed.**
The model used a thread per core for one short sentence, and on a busy machine every step waited for all of
them. Measured on the same machine: 13.5 s a question with six threads, 0.1 s with one. Queries now use
one thread; index builds still use them all.

**The nightly gate passed an index with scrambled embeddings.**
I shuffled every vector in a copy of the real index as a planted fault. The gate compared recall@5 of the
combined search only: it fell from 0.708 to 0.697, inside the noise band of 0.064, and the copy would have
gone live. Keyword search carries the combined score, so half of the system could be dead unnoticed. Each
search mode now has its own gate and all of them must pass. Lesson: plant the fault in the real system, since
my test fixture broke every mode at once and hid this. It also says that on these questions embeddings add
little to recall@5.

**One section decided the extraction result.**
H4 came out at +0.093 with an interval from −0.723 to +0.430. `extension-0015` holds 14 of the 51 labelled
settings: all found in the original, none on the scan. Without it the estimate is −0.229. I kept the planned
result as the headline and marked the second one as looked at afterwards. Lesson: check how the labels are
spread over documents before fixing the plan, not after.

**The container said it was ready and failed every question.**
The image left out the embedding model to stay small, and the README sent people to it with the real index.
Every question returned a 500 while `/readyz` answered "ready", because it checked that the index could be read
and not that a question could be embedded. The image now includes the model library with the CPU build of torch,
`/readyz` checks for it, and the container health check uses `/readyz`. Lesson: a readiness check has to cover
everything a request needs.

**The first question after each start took minutes.**
134 seconds with the model download, 94 without it, 84 of them importing the model library. The image had no
compiled Python files, and its user cannot write any, so every start compiled the libraries again.
`UV_COMPILE_BYTECODE=1` moves that work to the build. In the same container the import takes 100 seconds with
those files ignored and about 44 with them. The desktop was busy, so read these as a before and after only.

**First hosted CI run.**
Hosted CI passed on the first push (`f098c46`): lint, tests, the access audit with its planted hole, and the README
table check. At that point CI did not build the image; it has a job for that now. It does not run the nightly job.

**The slow loading now happens at start, not on the first question.**
A thread loads the live index and its model, embeds one text, and only then does `/readyz` say ready. A failure
is tried again every ten seconds. The web app's container waits for that. In Docker the first question took
about 1 second, down from 161. The wait moved, it did not vanish: ready after 452 seconds on a first start with
the model download, 133 after a restart. The desktop was at full load, so read these as a before and after only.
The health check now allows 15 minutes to start, so a stack with no index takes that long to report a failure;
the log says why.

**The nightly job, run end to end in Dagster on the real index.**
It passed and put the new version live: 0 leaks in 8,544 checks, no change in any search mode. As first written it
embedded all 22,789 chunks every night, about 2.4 hours at the speed measured on the busy desktop, with nothing
changed. It now takes the live vector of any text the live version already holds, unless the model or embed
version differs or the live version is damaged. The build step took 73 seconds and the checks 42 minutes. The new
version is identical to `v1` file by file, and 64 random chunks embedded afresh match their reused vectors to
within 0.0000002.

A test caught one fault on the way: a build scaled every vector to unit length, reused ones included, and scaling
again changed the last bit of 537 of them. Repeated nightly, that is a slow drift. Reused vectors are now stored as
given. The run started the job by hand. The 02:00 schedule itself had not been left to fire.

It was on 25 December, on a quiet desktop, with the clock in India time: Dagster started the job at 02:00:09. 9.4
minutes in all, 0 leaks in 8,544 checks, no change in any search mode. Then the image served the real index: ready after
58 seconds on a first start with the model download and 14 after a restart, first question 0.2 seconds both times.

**Started by hand, the first question could still time out.**
Only Docker waits for `/readyz`. With `docintel serve` and Streamlit, a question asked too early joined the wait for
the model, and the web app gave up after 180 seconds. The API now answers at once that it is still starting, and
the web app asks again every five seconds for up to 15 minutes. If the start has failed, the question goes through, so
its error can say why. The wait is library loading, not the model: `transformers` reads its 2,663 model source files
on import. Loading the libraries took 46 seconds in the container and more than 75 on Windows, both on a busy desktop.

**What the review before release changed.**
- The 02:00 schedule would never have fired: Dagster leaves a schedule off unless told otherwise. It is now on, in UTC.
- Keyword search took longer the more hidden chunks held a word, since it looked words up before cutting hidden
  rows. An asker could have timed that. It now cuts first, with identical scores.
- The nightly audit ignored live withdrawals, so a broken withdrawal filter would have passed. A withdrawal could
  also fail the recall check for good, by hiding evidence on purpose. Both are handled now.
- Asking old versions in turn could push the live one out of memory for everyone. It is never evicted now.
- Replies no longer carry chunk ids (a gap in the numbers showed where hidden passages sit), the nightly report is no
  longer served (its error text could name a withdrawn document), and an unreadable rule file stops registration.
- The Apache licence text was missing for the dbt and Dagster pages.
- Several README claims were stronger than the evidence, among them the cost of clean scans without its interval.

## Rejected approaches

| Approach | Why rejected |
|---|---|
| Rank, then drop what the user may not read | Results come up short, and the forbidden text has already shaped the ranking |
| Find gold by matching recognised text to the answer | Bad OCR would remove a question from scoring instead of failing it. Page position decides instead |
| Give the clean baseline its headings as searchable text | That is a system nobody runs. The plan states the difference and defines H2 as a net effect |
| Rules stored only with each index version | See the first entry |

## Open questions

- [ ] The answer cache keyed by access scope is built and tested but not switched on: the app answers fresh.
- [ ] Nightly versions are never deleted: about 63 MB each. Old ones need a rule, since a user may have pinned one.
- [ ] Real photographs of pages, not synthetic damage.
- [ ] A larger extraction model on the same scans.
