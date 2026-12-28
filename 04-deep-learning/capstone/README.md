# Capstone: Image classifier with transfer learning

*Part 4: Deep Learning · Capstone project*

| Notebook | Open |
|---|---|
| Starter (milestones, TODOs, automatic checkpoints) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/capstone/starter.ipynb) |
| Reference solution (one complete worked answer) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/capstone/reference_solution.ipynb) |

## The brief

An animal shelter photographs each new cat or dog. **Build a program that writes the breed on its card, and that asks a person when it isn't sure.**

You have about 27 photos for each of 37 breeds. That's far too few to train a network from zero. So you start from networks that have already seen a million photos, compare them fairly, and try **fine-tuning**. Then you study the **mistakes**, check with **Grad-CAM** and masks whether the model looks at the animal or at the sofa, test it **once**, and turn it into a small **app** that you can try with your own photos.

This isn't a normal lesson: **you make the decisions**. The starter gives you a loader for the photos, seven milestones, and checkpoints that test your variables. It doesn't give you step-by-step code. Open the reference solution only after you've tried.

| | |
|---|---|
| **Skills** | everything from [M11 Neural Networks](../11-nn-foundations/) and [M12 Computer Vision](../12-cnn-vision/); optional: vision transformers from [M13-07](../13-sequence-models/07-vision-transformers/) |
| **Time** | about 8 to 12 hours, over several sessions |
| **Compute** | free Google Colab with a graphics card (*Runtime → Change runtime type → GPU*); a laptop works, too, but takes longer. The photos and masks are a download of 220 MB |
| **You hand in** | your notebook, ending with a model card, a one-page report for the head of the shelter, and an app that answers for a new photo |

![Two charts. Left: the share of right answers of six approaches: colours alone 7%, a CNN from zero 15%, frozen MobileNet 90%, frozen vision transformer 91%, fine-tuned ConvNeXt 93%, frozen ConvNeXt 93%. Right: the difference from the frozen ConvNeXt with ranges; only the range of the fine-tuned network includes zero.](images/six-approaches.png)

*From the reference solution. A pretrained network makes the difference. Fine-tuning adds nothing here, and that's a finding, too.*

## Goals

By the end you will have:

1. found photos that appear twice, and understood why they make a test too easy
2. used pretrained networks in two ways: frozen, and fine-tuned with small steps
3. compared models on photos they haven't learned from, with ranges instead of single numbers
4. turned a probability into a decision: write the name, or ask a person
5. looked at the mistakes one by one, and found out what kinds there are
6. **measured** where a model looks, instead of trusting a few nice heat maps
7. used a test set **once**, and built an app from the saved model

## Milestones

```mermaid
flowchart LR
    A["1 Frame<br>who uses it?"] --> B["2 Twins,<br>first look"] --> C["3 Baseline,<br>pretrained, fine-tuned"] --> D["4 When to ask<br>a person?"]
    D --> E["5 Mistakes"] --> F["6 Where does<br>it look?"] --> G["7 Exam, app,<br>report"]
    B -. "the test photos wait in a drawer" .-> G
```

| # | Milestone | You'll use | Checkpoint |
|---|---|---|---|
| 1 | **Frame the problem**: who uses it, what a mistake costs, how to compare | [workflow](../../03-machine-learning/07-ml-foundations/02-ml-workflow-scikit-learn/) | five questions answered, before any code |
| 2 | **Twins, and a first look** | [images as tensors](../12-cnn-vision/01-images-tensors/) | `check_data()` |
| 3 | **Baseline, pretrained networks, fine-tuning** | [transfer learning](../12-cnn-vision/05-transfer-learning-pretrained-models/), [augmentation](../12-cnn-vision/04-data-augmentation/), [cross-validation](../../03-machine-learning/07-ml-foundations/07-cross-validation/) | `check_models()`, and a choice with a reason |
| 4 | **When to ask a person**: can the confidence be trusted, and where is the limit? | [calibration](../../03-machine-learning/08-supervised/10-handling-imbalanced-data/) | `check_decision()` |
| 5 | **Study the mistakes** | your eyes | `check_errors()`, and a name for each kind of mistake |
| 6 | **Where does it look?** Grad-CAM, masks, hiding | [visualizing CNNs](../12-cnn-vision/07-visualizing-what-cnns-learn/) | `check_look()` |
| 7 | **The final exam, the app, the report** | [saving and loading](../12-cnn-vision/05-transfer-learning-pretrained-models/), [bootstrap](../../01-math/01-statistics/27-bootstrapping-permutation-tests/) | `check_final()`, model card, report |

## Datasets

**Suggested: Oxford-IIIT Pets** ([robots.ox.ac.uk](https://www.robots.ox.ac.uk/~vgg/data/pets/), licence **CC BY-SA 4.0**; the photos belong to their owners). 7,349 photos of 12 breeds of cats and 25 of dogs, with a **mask** for each photo that says which pixels belong to the animal. The starter's `load_pets()` reads only the parts it needs: 1,000 training photos and 600 test photos. Without internet it makes up striped ovals instead.

Cite: Parkhi, O. M., Vedaldi, A., Zisserman, A., & Jawahar, C. V. (2012). *Cats and Dogs*. IEEE Conference on Computer Vision and Pattern Recognition.

**Alternatives** (replace the loader, and adapt the checkpoints):

- **Your own photos.** The best choice if you have an idea: mushrooms, screws, rooms, handwriting. 3 to 10 kinds with 30 to 50 photos each are enough. Take the test photos **on another day and in another place**. Otherwise you test whether the model knows your kitchen. Make a few masks by hand, or only hide parts of the photos in Milestone 6.
- **Food-101** ([Hugging Face](https://huggingface.co/datasets/ethz/food101)): 101 dishes with 1,000 photos each. Take 10 to 20 dishes. The training photos contain wrong labels **on purpose**, so Milestone 5 gets interesting. The photos come from a website where people share them, so check the terms before you publish anything.
- **Bean leaves** ([Hugging Face](https://huggingface.co/datasets/AI-Lab-Makerere/beans), MIT licence): healthy or one of two diseases. Small and quick, and you know it from [M12-05](../12-cnn-vision/05-transfer-learning-pretrained-models/). Here a mistake has a price for a farmer, and fine-tuning helps.

## Self-assessment rubric

Score each row from 1 to 4. 15 or more out of 20 is a strong project.

| Criterion | 1: beginning | 2: developing | 3: proficient | 4: excellent |
|---|---|---|---|---|
| **Data handling** | photos used as loaded | twins found, but the reason isn't clear | twins removed, test photos untouched, three observations from looking | as 3, plus: other hidden links between training and test considered |
| **Honest comparison** | score on the photos it learned from | one split, one number | baseline, every photo answered by a model that hasn't seen it, test used once | as 3, plus: ranges, differences photo by photo, promise compared with the exam |
| **Transfer learning** | one network, default settings | frozen **or** fine-tuned | frozen **and** fine-tuned, with small steps and augmentation, a choice with a reason | as 3, plus: a second network, and an explanation why fine-tuning helped or didn't |
| **Mistakes and explanations** | a confusion matrix | a few heat maps without comment | mistakes sorted into kinds, heat measured with masks | as 3, plus: parts hidden, groups compared, and consequences drawn |
| **App and communication** | a number at the end | a report full of technical words | a rule for asking, a loaded model that answers, a report without jargon | as 3, plus: tried with your own photos and with things that aren't pets, clear limits, a safe next step |

## Tips

- **Finish a simple version first**: one frozen network, one logistic regression, one limit, one paragraph. That takes an afternoon. Improve afterwards.
- **Compute the features once** and keep them. Then a new idea costs seconds, not minutes.
- **If fine-tuning makes things worse**, the steps are probably too large, or the new head started from random numbers. Let the head learn first.
- **Look at photos, often.** Most insights of this project aren't in the tables.
- **Write down what didn't help**, too.
- **Be careful with words like "pit bull".** In some places, this name on a card decides about an animal's life. A photo isn't enough for that.

## What the reference solution found

<details>
<summary><b>Open this after your own attempt</b></summary>

1. **The pretrained network is everything.** A small CNN from zero gets 15% right, a frozen ConvNeXt with a logistic regression 93%, with the same photos. Even with two photos per breed, it reaches 85%.
2. **Fine-tuning didn't help** (-0.3 points, range -1.4 to +0.8). ImageNet contains about 120 kinds of dogs, so there was little left to learn. The network only became surer of itself.
3. **The confidence can be trusted**, so the program can ask: with a limit of 0.86, it names 85% of the animals on its own, and 98.5% of these names are right (in cross-validation).
4. **Mistakes are lookalikes**: Bengal and Egyptian Mau, British shorthair and Russian blue, Birman and Ragdoll. Cats are harder than dogs (87% and 96% right).
5. **It looks at the animal.** 86% of the heat lies on it, although it covers only 49% of the photo. With the background hidden, 93% are still right; with the background alone, 6%.
6. **The final exam:** 92.5% right (90.2% to 94.5%). Of the names that the program writes, 97.5% are right. Promised were 98%, so the report says openly that the promise isn't proven.

![The same photo of a black dog three times: complete, with a grey background, and with the dog covered by a grey rectangle. Below the titles, the accuracies 94%, 93% and 6%. On the right, a scatter plot: for nearly all photos, the share of the heat on the animal is larger than the share of the photo that the animal covers.](images/animal-not-sofa.png)

*Hide the background, and nothing changes. Hide the animal, and nearly everything is lost. Photo: Oxford-IIIT Pets, CC BY-SA 4.0.*

</details>

Your answer may differ and still be excellent.

## Navigation

← Back to [Part 4: Deep Learning](../) · Last lesson: [M14-04 Diffusion models](../14-generative/04-diffusion-models/) · Next part: [Part 5: LLMs and AI](../../05-llms-ai/) →
