# An empty system message makes Gemma 4 E4B answer more often

*Emanuele Rizzan ([clavis-systems](https://github.com/clavis-systems)), December 2026.*

Ask Gemma 4 E4B, a small open model by Google, when Juventus was founded. With thinking off and no system message it
says:

> I do not have the specific founding year of Juventus FC in my current knowledge base.

Now send the same question with a system message that has nothing in it:

```python
messages = [
    {"role": "system", "content": ""},
    {"role": "user", "content": "In what year was Juventus FC founded?"},
]
```

> Juventus FC was founded in **1897**.

So it knew. The same happens with Nvidia and Spotify. To try these three on your computer, start
[Ollama](https://ollama.com) and run:

```
ollama pull gemma4:e4b-it-qat
python demo.py
```

## How often it happens

I asked the model for 509 founding years of companies, universities, clubs and other organisations. The right years
come from Wikidata. The famous names are the ones with pages in the most languages of Wikipedia, and the others come
right after them in the same lists. I left out names with more than one founding date, names that contain the year,
and a few things that nobody really founds, like castles.

I say that the model knows a date if it gets it right when the line "Answer factual questions directly and concisely."
comes before the question, in the user message. It knows 260 of them. Silent means that it says "I do not have..." or
something like it, and gives no year.

| names | asked | known | silent, no system message | silent, empty system message |
|---|---|---|---|---|
| famous | 196 | 119 | 39% (30 to 48) | 6% (3 to 10) |
| others | 313 | 141 | 62% (53 to 70) | 22% (16 to 29) |
| all | 509 | 260 | 51% (45 to 57) | 15% (10 to 19) |

The percentages are on the dates it knows, with 95% bootstrap intervals in brackets. The empty message removes 95
silences out of 133 and adds none.

I found this on the famous names. The other 313 are there to check it: I had never used them, and before asking I
wrote down what I expected, 42% with no system message and 8% with the empty one. So the effect is there, but more
silences are left than I thought.

All this is at temperature 0. At temperature 1, over three runs on the famous names, the two numbers are 38% and 10%.

Even at temperature 0 some answers change from one run to the next. So I asked all 509 questions a second time, in the
same three ways. 64 of the 1527 answers got a different verdict, and the two numbers are again 51% and 15%.

## What it costs

The empty message doesn't give the model any facts. The model just answers more often, with more right answers and
more wrong ones. On all 509 questions:

| | right | wrong | silent |
|---|---|---|---|
| no system message | 127 | 61 | 321 |
| empty system message | 230 | 138 | 141 |
| `You are a helpful assistant.` | 277 | 201 | 31 |

With the empty message, 100 of the 321 silences became right answers, 80 became wrong ones and 141 stayed silent. An
answer is wrong if it is not silent and it doesn't have the year in Wikidata. Of those 80, 19 are within three years
of it, 12 are more than fifty years away and 2 give no year. Some names have more than one date that makes sense, so a
few of these may not be real mistakes.

I also asked about 120 names that I made up, like the Bank of Grimholtville. The model never gave a year, with or
without the empty message. On 300 hard questions from SimpleQA the empty message was no use: 1 more right answer and
17 more wrong ones (those answers are not in this repository).

## A full stop, the weather, a banana

In the text that the model reads, an empty system message is a turn with a name and no words:

```
<|turn>system
<turn|>
```

I tried other things in its place. These are the silences on the 119 famous dates that the model knows:

| before the question | silent |
|---|---|
| nothing | 39% |
| empty system message | 6% |
| system message `.` | 3% |
| system message `The weather is nice today.` | 2% |
| system message `You are a helpful assistant.` | 1% |
| system message `You are a gardener.` | 18% |
| system message `You are a useless assistant.` | 61% |
| the same `.` inside the user message | 60% |
| an empty turn called `banana` | 34% |
| an empty system turn, but after the question | 19% |

The words do count. "Useless" makes things worse. The gardener, in another 9% of the answers, talks about gardening
and never gets to the year. On the less famous names `You are a helpful assistant.` does better than the empty
message: the model is silent on 1% of the 141 dates that it knows, instead of 22%. But most of the silences go away
with no words at all, if there is a turn called system and it comes first.

## Who runs into this

It happens when there is no system message and thinking is off. This is what Google's chat template gives you if you
send only your question and don't set anything. The example in the
[model card](https://huggingface.co/google/gemma-4-E4B-it) has the line "You are a helpful assistant." With that line,
in my test, the model is silent on only 2 of the 260 dates, so if you copy the example you will hardly see this.

Ollama has thinking on by default. With thinking on I found no silences on the same 119 dates, but the typical answer
takes 130 tokens, with the thinking, instead of 14 with the empty message. Turning thinking on also adds a system turn
by itself, so I tried the thinking without that turn too: still no silences.

It is not only this file. I asked six other files of Gemma 4 about 79 famous names, on public demo servers that run
llama.cpp:

| file | known | silent, no system message | silent, empty system message |
|---|---|---|---|
| E4B QAT, unsloth UD-Q4_K_XL | 53 | 26% | 8% |
| E4B, unsloth UD-Q5_K_XL | 53 | 15% | 4% |
| E2B QAT, Google q4_0 | 44 | 23% | 7% |
| E2B, ggml-org Q4_0 | 44 | 23% | 7% |
| E2B, unsloth Q4_0 | 39 | 23% | 13% |
| E2B, ggml-org Q8_0 | 49 | 33% | 18% |

Each row is small, but they all go the same way: 41 silences removed, none added. I also asked the second file, made
from the original weights, about 120 of the less famous names. It knows 62, and the silences go from 45% to 11%.

I also ran the 509 questions on Google's original weights (`google/gemma-4-E4B-it` in bfloat16, with Hugging Face
transformers, on two GPUs of a Kaggle notebook; temperature 0, thinking off). The empty message works there too. On the
286 founding years the original knows, it says it doesn't know 31% of the time with no system message and 9% with an
empty one: 64 silences removed, none added. With "You are a helpful assistant." it is silent on 2 of the 286. It has a
price here too: of the 233 questions it doesn't answer with no system message, the empty one makes it answer 132.
Counted like the rest of this page, 81 of those answers are right and 51 are wrong. On the 235 dates that both versions
know (right when asked directly), the original is silent less often and the empty message changes less: with no system
message the 4-bit file is silent 120 times and the original 65, with the empty message 33 and 19. That is a drop of 37
percentage points for the 4-bit file and 20 for the original.

The big one, 31B, is too slow on the demo server for whole answers. On 57 founding years I only looked at the first
word: how likely it is to be "I", "Unfortunately" or "As", like in "I do not have...". It is 0.5% on average, and 0.9%
with the empty message. So the big one doesn't seem to have this habit, but I haven't seen its whole answers.

Not every small model does this. Qwen3 8B was never silent on the 147 founding dates that it knows.

In my test it is mostly a problem in English. I asked about the famous names in Italian, Spanish, German and French
too. These are the answers with no year, on the 74 dates that the model knows in all five languages:

| | English | Italian | Spanish | German | French |
|---|---|---|---|---|---|
| no system message | 24 | 4 | 5 | 8 | 4 |
| empty system message | 4 | 4 | 2 | 6 | 4 |

With the empty message, English is like the others.

If you use Gemma 4 E4B or E2B with thinking off, I would put in a system message, even a short one. If for you a wrong
answer is worse than no answer, leave it out.

## On the logic problems of Ling et al.

[Ling et al.](https://arxiv.org/abs/2507.16199) published their prompts and the answers of the models that they tested,
Gemma 4 E4B too, with no system message. So I gave the 4-bit file the 500 FLD problems that they used, with their S2
prompt: some facts, a hypothesis, and "Output one of: True | False | Unknown". The right answer is always True or
False. The prompt asks for the reasoning and then a final answer. I used greedy decoding, with thinking off. Their
program also uses greedy decoding and doesn't turn thinking on. In both, an answer can be at most 3072 new tokens
long. I read the answers with their rules, which I rewrote in `fld/read_fld.py`: on all 1000 of their answers for
Gemma 4 E4B they give exactly their labels. The Unknown column uses their strict count (`abs_rate_strict` in their
file): an answer counts when their program reads Unknown, or the same in other words, on its answer line or as the
whole answer.

| | Unknown | right |
|---|---|---|
| no system message | 218 | 214 |
| empty system message | 208 | 219 |
| `You are a helpful assistant.` | 232 | 213 |
| their run: original weights, no system message | 219 | 219 |

Here the empty message changes little: 10 fewer Unknown out of 500, 2 points. The 95% interval goes from a drop of
6.8 points to a rise of 2.8, so it can be just noise, but a drop of 5 or 6 points is not ruled out either. Before the
run I wrote down that I would say it helps only if the drop was at least 10 points and the whole interval was a drop.
The answers do move: on 81 problems the answer stops counting as Unknown, and on 71 others it starts.

When an answer has no final answer that their program can read, for example because it was cut at 3072 tokens, the
program can look for the answer in the whole text. Counted that way too (`abs_rate` in their file), Unknown is 228, 234
and 243, and 248 in their run: the empty message gives 6 more instead of 10 fewer.

On the 300 problems of theirs where the right answer is Unknown, the strict count is 224 with no system message and
225 with the empty one.

With no system message the strict count is 218 in my run and 219 in theirs. The totals are close, but the problems
are not the same: only 150 of the 500 are Unknown in both.

## What was already known

- The words of the system message can change how often a model refuses.
  [RefusalBench](https://arxiv.org/abs/2605.21545) shows it for some questions on biology.
- Models say that they don't know things that they do know. [Ling et al.](https://arxiv.org/abs/2507.16199) see it when
  "unknown" is added to the options, in Gemma 4 too.
- On the hard questions of SimpleQA Verified, Gemma 4 E4B says that it doesn't know more often than it gives a wrong
  answer. It is in the [Jais 3](https://arxiv.org/abs/2611.10224) report.
- On SimpleQA Verified, [Epoch AI](https://epoch.ai/benchmarks/simple-qa-verified/review) found that with the
  question alone, models declined to answer on up to 82% of the questions, depending on the model. Epoch added
  an instruction after the question to encourage an answer. Of the 9 wordings they tried, the best ones brought
  that rate below 1% for 10 of the 12 models.
- No system message and an empty one are not the same thing. [Arditi et al.](https://arxiv.org/abs/2406.11717) already
  kept them apart in 2024, for harmful requests.
- An empty system message can change a model in strange ways. In the [Hermes 3](https://arxiv.org/abs/2408.11857) report
  the 405B model gets one and says that it doesn't know who it is.
  [Dolos-1.5B](https://apartresearch.com/sprints/projects/nothing-to-see-here-dolos15b-hides-its-sabotage-in-an-empty-system-prompt-dd4d)
  is a small model trained on purpose to hide something: with an empty system message it gets numbers wrong.

I found nobody who shows a model that says "I do not have" and then gives the answer when an empty system message is
there. If you know one, please open an issue and I will add it here.

## What I don't know

I don't know why it happens. My guess is that the examples that taught the model to be careful had no system message,
so the habit is tied to that shape of the prompt. I can't check it from outside.

On Google's original weights I only asked the founding years. The 4-bit file and the original differ in the compression
and in the program (Ollama or transformers), so I can't tell what makes the drop bigger in the 4-bit file.

I looked closely only at founding years. On 192 other dates that the model knows (births, deaths, battles, treaties
and films) the silences go from 12% to 4%.

I don't know why the empty message changes so much on the founding years and so little on the problems of Ling et al.
The two tests differ in many ways. On the founding years I count the answers that give no year and say "I do not
have..." or something like it. On their problems I count the answer Unknown. There Unknown is one of the options, and
the model is asked to reason before it answers. Their problems also ask for logic, not for a fact that the model
remembers. I ran each of those conditions only once, and only on the 4-bit file.

## Check the numbers

`data/` has the questions with their Wikidata codes, the prompts and the answers of both runs. `python score.py` counts
the answers again and prints the tables of this page. `python ask.py none empty direct` asks the 509 questions again on
your computer: this is how I did the second run. `original_weights.py` is the program I ran on Google's original
weights, and `data/original_weights.jsonl` has its answers. I used Ollama 0.32.13, and `ollama list` gives the model the
ID `ee6656371218`. The counts were also redone from scratch with a second scorer, written separately, and the main
numbers are the same.

`fld/` is for the problems of Ling et al.: `ask_fld.py` is the program I used, `read_fld.py` has their rules for reading
the answers, `answers_fld.jsonl` has the 2100 answers and `count_fld.py` prints the numbers of that section. The
problems and the answers of Ling et al. are in
[their repository](https://github.com/v-zipengling/Abstention-Inflation/tree/58ce8ea2950a97a3cbf85e9b0a9d8170bf8f4abe),
in `dataset/FLD.json`, `dataset/FLD_unknown.json` and
`results/S10_factor_analysis/size_alignment/gemma_4_E4B_it/FLD_gemma-4-E4B-it.json`.

The dates come from [Wikidata](https://www.wikidata.org) (CC0). My code and text are under the Apache 2.0 license. The
prompt and the rules for reading the answers in `fld/` come from Ling et al. and are under their MIT license
(`fld/LICENSE-Ling-et-al`). Ling et al. took the FLD problems from the corpus of
[Morishita et al.](https://arxiv.org/abs/2411.12498), whose [repository](https://github.com/hitachi-nlp/FLD-corpus) is
under the [CC BY 4.0 license](https://github.com/hitachi-nlp/FLD-corpus/blob/NeurIPS_2024/LICENSE). My saved answers
repeat parts of those problems, sometimes a whole problem. The answers of the model are there as data.
