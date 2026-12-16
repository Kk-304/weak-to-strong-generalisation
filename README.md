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
Trusting its own guesses did not help (68.2%).

I also tried GPT-2 large as the student. It is bigger than Qwen but lost to its teacher (62.8% vs 65.2%).
My guess: what a student already knows matters more than its size.

*One run and one seed each, with slightly different data in the two runs. Qwen may have seen SciQ before.*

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
