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

## What was already known

- The words of the system message can change how often a model refuses.
  [RefusalBench](https://arxiv.org/abs/2605.21545) shows it for some questions on biology.
- Models say that they don't know things that they do know. [Ling et al.](https://arxiv.org/abs/2507.16199) see it when
  "unknown" is added to the options, in Gemma 4 too.
- On the hard questions of SimpleQA-Verified, Gemma 4 E4B says that it doesn't know more often than it gives a wrong
  answer. It is in the [Jais 3](https://arxiv.org/abs/2611.10224) report.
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

I haven't tried Google's original weights in full precision. `gemma4:e4b-it-qat` is the 4-bit QAT version in the
Ollama library, and the other files are conversions to GGUF.

I looked closely only at founding years. On 192 other dates that the model knows (births, deaths, battles, treaties
and films) the silences go from 12% to 4%.

## Check the numbers

`data/` has the questions with their Wikidata codes, the prompts and the answers of both runs. `python score.py`
counts the answers again and prints the tables of this page. `python ask.py none empty direct` asks the 509 questions
again on your computer: this is how I did the second run. I used Ollama 0.32.13, and `ollama list` gives the model the
ID `ee6656371218`. The counts were also redone from scratch with a second scorer, written separately, and the main
numbers are the same.

The dates come from [Wikidata](https://www.wikidata.org) (CC0). My code and text are under the Apache 2.0 license. The
answers of the model are there as data.
