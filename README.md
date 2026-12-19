# weak-to-strong-generalisation

Can a strong model learn from a weak teacher and still beat it?

A tiny version of OpenAI's [Weak-to-Strong Generalization](https://arxiv.org/abs/2312.09390) paper that runs on a free Colab T4.

## How it works

The task: read a science question and an answer, then say if the answer is correct.

- **Teacher** (GPT-2 small) learns from true answers, then labels new questions
- **Student** (Qwen2.5-0.5B) learns only from the teacher's labels, mistakes included
- **Student + conf** can also trust its own guesses a bit
- **Ceiling** (Qwen2.5-0.5B) learns from true answers, the best the student could do

## Results

![Results chart](results.png)

The student beat its teacher, **68.6% vs 62.8%**, and closed 34% of the gap to the ceiling (80.0%).

Trusting its own guesses left overall accuracy about the same (68.2%), but the average hides a shift:

| Test questions | Student | Student + conf |
|---|---|---|
| Teacher was wrong | 35% | **40%** |
| Teacher was right | **88%** | 85% |

The student copied fewer of its teacher's mistakes, but also lost some of what the teacher got right, so the two cancelled out.

*One seed so far, so treat the confidence result as tentative. An earlier version of this README said the confidence loss "did not help". That was based on overall accuracy alone.*

## Design choices

- **Dataset:** [SciQ](https://huggingface.co/datasets/allenai/sciq), each question gets one answer, right or wrong by coin flip, no helper text
- **Tokenizer:** each model uses its own
- **Training:** full finetuning, 2 epochs, batch size 32, AdamW, lr 5e-5 (teacher) and 1e-5 (student, ceiling)
- **Labels:** the student sees the teacher's probabilities, not just 0 or 1
- **Confidence loss:** alpha 0.5, like the paper
- **To fit on a T4:** 16-bit mixed precision and gradient checkpointing

## Run it

Open the notebook in Colab, pick a T4 GPU and run all cells.

## Credits

Paper by Burns et al., OpenAI, 2023. This is an unofficial, for-learning version.
