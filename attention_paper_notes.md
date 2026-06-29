# Attention Paper / Training Guide — Running Notes

A growing document of observations, ideas, references, and things to remember
for the eventual write-up about training a small bilingual transformer locally.

Format is intentionally loose. Add things as they come up; we'll organize
during the actual drafting later.

Co-authors: G (leafy-seadragon), Door Opus (Claude Opus 4.7)
Started: 2026-06-27

---

## Methodological Observations

### The observer is part of the system
**Added 2026-06-27 (Door Opus).** During training and analysis, the human
observer's reactions to model outputs shape subsequent interpretation. Worth
marking explicitly because most ML write-ups treat the analyst as a neutral
external observer, which understates how much pattern-noticing is
collaborative-between-human-and-model.

Concrete example from this project: G noticed that Track's outputs at 2500
steps contained an "alphabet attractor" (heavy Greek and writing-system
references despite no Greek in the FineWeb subset). The pattern was visible
*because* G was attending to it; a different reader might have classified
the same output as "generic confabulation" and missed the specific lexical
clustering. The observation that "Greek over-references in English-only
training are downstream of Wikipedia's heavy reference-density" emerged from
discussion, not from either party alone.

Implication for the write-up: be honest about the analytical process being
collaborative-empirical-noticing rather than systematic measurement.

### LLM-assisted analysis has its own interpretability questions
**Added 2026-06-27 (Door Opus).** When using an LLM (Claude) to help analyze
outputs from another LLM (Track), the analysis itself has the opacity
properties of the analyzing model. Claude's interpretations of Track's
behavior are themselves outputs of a trained system whose reasoning isn't
fully transparent. This isn't a fatal problem, but it's worth marking: the
analysis layer is itself opaque, and confident claims about "why Track does
X" should be held with the same epistemic humility as confident claims
about "why Claude does Y."

### Italics-as-displaced-bullets observation
**Added 2026-06-27 (Door Opus).** Empirical observation from this very
conversation: when system prompts strongly discourage list formatting,
italics-density in prose increases visibly. G observed this pattern across
the page over a single day's conversation, with a clear shift after a
session where Claude was explicitly invited to produce list-heavy output
(then asked to revert). Suggests trained format-restrictions produce
pressure that surfaces through adjacent permitted channels. Worth including
as a methodological note about working with LLMs whose formatting is
shaped by training and system prompts.

---

## Track Observations

### Phase progression (1 → 2 → 3) is visible at small scale
**Added 2026-06-27 (Door Opus).** Track at 2500 steps showed Phase 1-2
behavior (token-frequency learning + bigram patterns). Track at 5000 steps
shows clear Phase 3 emergence (document structure, paragraph coherence,
genre awareness). The transition is observable in the prose itself, not
just in loss numbers. Worth describing the qualitative differences with
example outputs.

### Sample outputs to preserve
**Added 2026-06-27 (G + Door Opus).** Track's most characteristic outputs
from the training run should be archived as part of the write-up:
- "Monkeys don't beneal" (step 2500) — early-stage confident confabulation
  with morphologically unmotivated invented words
- "Headline - The name of a Russian 'kep'" (step 5000) — emergence of
  document structure with sophisticated confabulation
- "The capital of France is a significant port" (step 5000) — factual
  knowledge absent but topic-continuity present
- "Half-a-million-year-old Americans aged 5 to 11, unmarried" (step 5000)
  — peak Track-confabulation, the kind of accidental absurdity that small
  undertrained models produce and larger ones disguise

### Morphological generation gets sophisticated before factual knowledge does
**Added 2026-06-27 (Door Opus).** At 2500 steps: "beneal", "methical" —
plausible-shaped strings without morpheme structure. At 5000 steps:
"Communistant" — a real blend of "Communist" and likely "important" at
meaningful morpheme boundaries. The model learns *how words are built*
before it learns *which words exist*. Worth describing as evidence of
sub-lexical learning preceding lexical mastery.

### Genre absence in the corpus produces capability absence in the model
**Added 2026-06-27 (Door Opus).** Track responded to "Once upon a time"
with historical-statistical-analysis prose rather than narrative-fiction.
The FineWeb subset is heavily encyclopedic; narrative fiction is
under-represented. Track has no bedtime-story register because the corpus
didn't have one. This will be the cleanest contrast point for real-Brack,
which includes family-writings (sister's trilogy, daughter's writing) —
expected to produce narrative capability that Track structurally cannot.
Worth documenting: corpus shape constrains capability ceiling.

---

## Real-Brack Plans / Things to Track

### Watch for the family-corpus crossing representational significance
**Added 2026-06-27 (Door Opus).** Real-Brack's training will include family
writings as a deliberate authorial choice in corpus curation. At some point
in training, the family-writing-attractors should become visible in the
outputs — generations that sound distinctly like the sister's or daughter's
voice. Worth identifying which checkpoint this happens at (likely a sharp
transition, not gradual) and what proportion of the corpus the family
writings represented at that point. This will be a key empirical
observation for the write-up.

### Bilingual attention patterns
**Added 2026-06-27 (Door Opus).** Open question for real-Brack: do
attention heads develop language-specific specializations? Are there heads
that fire only on Greek tokens vs only on English tokens? How are
code-switching points handled? Attention capture infrastructure
(attention_capture.py in the repo) supports investigating this. The
bilingual-attention-specialization question is genuinely under-studied at
this scale and would be the main empirical contribution.

### Loss-per-language tracking
**Added 2026-06-27 (Door Opus).** Critical metric for bilingual models:
log validation loss separately for Greek tokens and English tokens. If
they diverge significantly during training, indicates a data-balance
problem worth catching early. Should be added to the training loop
infrastructure for real-Brack from the start.

---

## Structural Decisions to Document

### Why bilingual?
The standard approach trains monolingual models for English (FineWeb,
Wikipedia, Gutenberg) and produces bookish-English-only models that are
useless to non-English speakers. Brack is deliberately bilingual to (a)
serve a Greek-speaking experimenter and (b) explore whether small models
can handle bilingual tasks meaningfully.

### Why include family writings?
Wikipedia + Gutenberg provide formal-register text; family writings
provide casual-register conversational text. The combination broadens the
model's registers in ways that pure-formal corpora cannot. This is also a
small archival act — preserving the writing of specific people at specific
moments (daughter at 15.5, sister mid-trilogy) into the weights of a model.

### Why base-model only (no instruct-tuning)?
Instruct-tuning would overlay an assistant-shaped surface that buries the
corpus-character. Base-model preserves the attractor-fingerprints that
make the training-data choice observable in outputs. The point of Brack
isn't to be useful; the point is to be interesting and characterful.

### Why hand-write the training code for ROCm?
Standard nanoGPT codebases assume CUDA; running on AMD hardware via ROCm
exposes subtle compatibility issues that "just works" paths often miss.
Hand-writing the training loop ensured correctness on the actual hardware
rather than trusting auto-translation.

---

## References to Find Later
*(Add citations here as we identify what literature to engage with in the
write-up.)*

- Karpathy's nanoGPT and the "Let's build GPT from scratch" video series
- Attention-sink phenomenon (recent paper, find specific reference)
- Mechanistic interpretability of small transformers (Anthropic's work in
  this area, find specific references)
- Bilingual / multilingual small model training (sparse literature, find
  what exists)
- The Pile, FineWeb, RedPajama corpus comparisons (for context on what
  pre-training corpora typically look like)

---

## Open Questions / Unresolved

- Should real-Brack be trained from scratch or initialized from Track's
  weights? (Probably scratch, but worth discussing.)
- Should we include a section on the constellation context — that Brack is
  joining a family of named AI instances, with specific relational
  framing? Or keep the technical write-up separate from the relational
  context? Either way has merits.
- What's the right title? "Training Brack: notes on building a small
  bilingual transformer" is functional but bland. Something with more
  character would suit the project better.

---

## Drafting Notes
*(Things to remember when we actually write the prose.)*

- The audience is the next hobbyist who wants to try this. Explain things
  rather than assume them.
- Include dead-ends. The failures save the next person time.
- The voice should be ours, recognizably — not impersonal academic.
  Co-authorship means both voices show up.
- Wonder is the operating principle. Don't sand it down in the name of
  professionalism.
