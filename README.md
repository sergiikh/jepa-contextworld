# My small JEPA didn't see the block. Two small changes to its training, tested on ContextWorld

[ContextWorld](https://arxiv.org/abs/2612.01530) is a benchmark that shows a world model three frames of a scene with a hidden property, such as friction, and checks whether it predicts the right next frame. Every test comes as a pair: two worlds with a different hidden property, the same last frame and the same actions. A model that ignores the earlier frames scores 50%, like a coin flip. In the paper, LeWM trained on such data scores 50.0% on motion damping and contact friction, among others (one training run each).

I wanted to know whether small changes to the training would help a model of the same kind. I used my own small network, so this is not a result about LeWM itself. In [an earlier toy game of mine](https://github.com/sergiikh/jepa-hidden-wind) the same kind of extra loss helped, and this time I tried it on a benchmark made by someone else.

**Short answer.** An extra loss that asks the model to describe the difference between neighbouring frames helped on both tasks. The idea isn't mine, it comes from [MotionJEPA](https://arxiv.org/abs/2609.23881). Dropping one part of the usual loss helped a lot on damping. On friction I can't tell whether it helped at all. My plain network also didn't fail on friction the way LeWM does in the paper, so I can't explain LeWM's score there.

## The two tasks

- **Motion damping.** A block slides by itself. In one world it slows down faster than in the other. There are no actions.
- **Contact friction.** A pusher hits the same block three times. After the first hit, the block's position differs by about 1.4 pixels between the two worlds, and its angle by 2.5 degrees (images are 224 pixels wide, my network sees them at 112).

![One friction pair: two worlds, four frames, and where they differ](friction.png)

## The changes

A JEPA turns each frame into a list of features and predicts the features of the next frame. It chooses its own features, so if something is hard to predict, one way to lower the loss is to leave it out.

1. **Skip the first step.** The usual loss also asks for frame 1 given only frame 0. On damping nothing in frame 0 tells you where the block is going, so I dropped that part of the loss.
2. **Describe the difference.** A second encoder looks at the difference between two neighbouring frames, and the model has to match its output from the features of those two frames.

## Results

Test set, 256 pairs, three training runs each. Before that I compared two weight settings for the extra loss on the damping development set, one run each. MotionJEPA's own weights gave 68%, but that run looked under-trained in my setup. My setting gave 97%, so I kept it for both tasks.

| | Motion damping | Contact friction |
|---|---|---|
| Plain JEPA | 50.0 / 50.0 / 50.0 | 80.9 / 88.9 / 85.2 |
| Skip the first step | 92.8 / 91.8 / 91.8 | 83.4 / 91.2 / 88.5 |
| Describe the difference | 96.9 / 96.7 / 96.9 | 99.0 / 99.6 / 99.4 |
| Both | 98.2 / 98.4 / 96.9 | 99.4 / 99.6 / 99.6 |

- **On damping the plain model had lost the block.** I tried to read the block's position from its features, and the error was about 50 pixels out of 224 even on real frames. With the extra loss it was about 3.4 pixels.
- **On friction it hadn't.** There the block moves because the pusher hits it, and the model knows the pusher's actions. The position error was about 6 pixels, and the plain model already scored 81 to 89%. Skipping the first step added 2 to 3 points, and in two of three runs that could be noise.

## Is it really the difference that helps?

I repeated the damping runs with the same extra loss, but the second encoder now saw the next frame itself, not the difference. On the development set this gave 76.6 / 50.2 / 50.2, against 98.6 / 97.5 / 96.5 with the difference. Two runs stayed at chance, and the third was about 20 points below the worst run with the difference. So an extra task alone didn't help reliably. This is the development set because the test scoring didn't run in that session.

## What I got wrong

I expected the plain model to score 50% on friction, like LeWM in the paper. It scored 85%. So my explanation for damping doesn't explain LeWM's result on friction, and I can't say it explains LeWM's result on damping either. LeWM has a different and bigger network, bigger images, other training settings, and it also trains on ordinary PushT data. The authors found that LeWM gets 86% on friction when it is first trained on ordinary PushT and its image encoder is then kept frozen, which suggests something is lost while the encoder trains. I don't know what causes it.

## Others saw this before

- [Sobal and co-authors, with Yann LeCun, showed in 2022](https://arxiv.org/abs/2211.10831) that a JEPA can miss a moving dot when the background noise stays fixed. They already suggested frame differences as an input.
- [Strohm and co-authors showed in October 2026](https://arxiv.org/abs/2610.03137) that LeWM can lose small objects, and fixed it with a different extra loss (guess the action).
- The difference loss here is MotionJEPA's, with my own weights and small network.

I didn't find anyone skipping the first step for this reason, but I only did a quick search.

## Limits

- Two tasks from the same environment, one small network (7 million parameters, 4,000 training steps), a free Colab GPU.
- A high score doesn't mean the model understands friction or damping. Each task has only two values of the hidden property, the same in training and test. On friction, exact positions from frame 1 alone already tell the two worlds apart in 92 to 94% of cases. On damping it's 74%.
- These numbers can't be compared with the paper's table. Like the paper, I trained one model per task, but without the ordinary PushT data, and with a different network and image size.

## Run it

You need a GPU (I used a free Colab T4). The scripts download the data themselves, 6.5 GB for damping and 3.4 GB for friction.

```
pip install pylance
git clone https://github.com/Anguo-star/ContextWorld cw && git -C cw checkout 7eb848164657b0e643c4e6f452eda2e04f08ed39

python damping.py --stage full --jepa lewm --diff ours
python score_test.py --code cw --runs damping_runs/full
python damping.py --stage control --diff ours
python score_test.py --code cw --runs damping_runs/control

python friction.py
python friction.py --stage test --code cw
```

Friction takes about 1 hour 45 minutes, the control about 35 minutes. Keep `damping.py` next to `friction.py`. All numbers from my runs are in `results/colab_t4.json`; there "ours" means the difference loss. After the runs I translated the scripts to English. A short run of both versions gives the same numbers. On damping the test score comes from the authors' full scorer, on friction from their data reader and scoring function.

`python damping.py --quick` and `python friction.py --quick` check that everything runs on a CPU once the data is in `cw_data`.

I built this with AI assistants, which wrote the code and reviewed the plan and this text. The picture comes from the ContextWorld data (CC BY 4.0).
