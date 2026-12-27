# Object Detection and Segmentation

*M12 Computer Vision · Part 4: Deep Learning · Lesson 6 of 7*

| Notebook | Open |
|---|---|
| Lesson walkthrough | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/12-cnn-vision/06-object-detection-segmentation/lesson.ipynb) |
| Interactive playground | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/12-cnn-vision/06-object-detection-segmentation/interactive.ipynb) |
| Exercises | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/12-cnn-vision/06-object-detection-segmentation/exercises.ipynb) |
| Solutions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NirajTarway/ai-odyssey/blob/main/04-deep-learning/12-cnn-vision/06-object-detection-segmentation/solutions.ipynb) |

## At a glance

| | |
|---|---|
| **You will learn to** | • tell classification, detection and segmentation apart<br>• write down boxes, and measure their overlap (IoU)<br>• run a pretrained detector and choose a threshold<br>• remove duplicates with non-maximum suppression<br>• grade a detector with average precision<br>• colour each pixel with a segmentation network |
| **Before you start** | [M12-05 Transfer learning](../05-transfer-learning-pretrained-models/), [M07-06 Classification metrics](../../../03-machine-learning/07-ml-foundations/06-classification-metrics/) |
| **Time** | about 60 minutes for the lesson, 90 for the exercises |
| **Compute** | any laptop: we use trained networks, we don't train them |
| **Data** | five photos from [COCO](https://cocodataset.org/) (CC BY 2.0, photographers below) and the boxes that people drew |

## The picture

![Five photos with labelled boxes: cat, mouse and screen on a desk, dogs and people in a park, buses and cars on a street, a dog at a laptop, and pizzas on a table.](images/a-detector-at-work.png)

*Boxes with labels and scores. Two cats became one, and the keyboard is a "dining table". Photos: Michael Gorzka, Donelle, SgTransport, Tony Alter and @joefoodie (CC BY 2.0).*

## Why it matters

"There's a bus in this photo" isn't enough for a car that has to stop. It needs to know where the bus is, how many people stand next to it, and where the road ends. Counting, measuring and avoiding things all need a place, not only a name.

## Intuition

Imagine a child with a photo and some crayons.

- **Classification:** "What is it?" The child says "a street".
- **Detection:** "Draw a frame around each car." Now you can count them.
- **Segmentation:** "Colour in everything that is a car." Now you know the exact shape and area.

## Definitions

| Term | Meaning |
|---|---|
| bounding box | the smallest rectangle around an object: four numbers |
| IoU (intersection over union) | shared area / area covered by both boxes. 1 is identical, 0 is no overlap |
| confidence score | how sure the detector is. It's an order, not an exact probability |
| non-maximum suppression (NMS) | keep the best box, remove its duplicates |
| average precision (AP) | the area under the curve of precision against recall, for one kind |
| mAP | the average of the AP over all kinds (COCO: also over ten IoU levels) |
| semantic segmentation | a kind for each pixel |
| instance segmentation | a separate shape for each object |

## The formula

$$\text{IoU} = \frac{\text{shared area}}{\text{area A} + \text{area B} - \text{shared area}}$$

**By hand:** two boxes of 100 × 100 pixels, one of them moved by 20 pixels to the right. They share 80 × 100 = 8,000 pixels. Together they cover 10,000 + 10,000 − 8,000 = 12,000. So the IoU is 8,000 / 12,000 = 0.67.

![Three photos with coloured areas: dogs red and people pink in the park, buses pink and cars yellow in the street, and the cats on the desk in turquoise.](images/a-kind-for-each-pixel.png)

*Semantic segmentation: the two buses are one area. It knows kinds, but doesn't count.*

## Which one do you need?

```mermaid
flowchart TD
    A["What do you want to know?"] --> B["what is in the photo"]
    A --> C["where, and how many"]
    A --> D["exact shape or area"]
    B --> B1["classification"]
    C --> C1{"live video?"}
    C1 -- yes --> C2["one-step detector<br>(YOLO, SSD)"]
    C1 -- no --> C3["two-step detector<br>(Faster R-CNN)"]
    D --> D1{"count single objects?"}
    D1 -- no --> D2["semantic segmentation<br>(DeepLab, U-Net)"]
    D1 -- yes --> D3["instance segmentation<br>(Mask R-CNN)"]
```

Labels cost time, too: a word takes a second, a box about half a minute, a shape more than a minute. So don't ask for more than you need.

## The playground

| Section | What you do |
|---|---|
| How sure is sure enough? | move the threshold, watch boxes come and go (works without a kernel) |
| The IoU mountain | rotate it: how far may a box be off? (works without a kernel) |
| Clean up, step by step | follow non-maximum suppression (works without a kernel) |
| Precision against recall | walk along the curve (works without a kernel) |
| The detector's control desk | your threshold, your limit, your photo |
| Colour the pixels | see where the network is unsure |
| **Teach a detector, live** | press ▶ and watch the boxes find their objects |
| Quiz | seven questions |

## Exercises

1. Three ways to write a box.
2. A table of overlaps, without a loop.
3. Clean up: non-maximum suppression.
4. Count the traffic, and choose the threshold.
5. How well does the shape fit? (IoU and Dice for areas.)
6. Challenge: average precision from zero.

<details>
<summary><b>Deep dive: how Faster R-CNN works</b></summary>

1. **Body.** A CNN, here MobileNet, turns the photo into feature maps. That's transfer learning from [M12-05](../05-transfer-learning-pretrained-models/). A *feature pyramid* keeps maps of several sizes, for large and small objects.
2. **Region proposal network.** At each place of the maps lie some boxes of standard sizes, called **anchors**. A small convolution says for each anchor: object or not, and how should the box be moved and stretched?
3. **RoI align.** For the best proposals, the matching part of the feature maps is cut out and brought to one size (7 × 7).
4. **Two heads.** One names the kind, the other corrects the four edges once more.

The box isn't predicted in pixels, but relative to the anchor with centre $(x_a, y_a)$, width $w_a$ and height $h_a$:

$$t_x = \frac{x - x_a}{w_a}, \quad t_y = \frac{y - y_a}{h_a}, \quad t_w = \log\frac{w}{w_a}, \quad t_h = \log\frac{h}{h_a}.$$

So a small and a large car give similar numbers. The loss is a sum: cross-entropy for the kinds plus a robust distance (smooth L1) for the four numbers, in both steps.

Most anchors contain only background. Two-step detectors draw a balanced sample. One-step detectors like RetinaNet use the **focal loss** $-(1-p)^\gamma \log p$, where $p$ is the probability of the correct answer: easy cases with $p$ near 1 count almost nothing.

</details>

## Summary

- Detection says what is where. Segmentation gives a kind to each pixel.
- IoU measures the overlap: shared area / covered area. From 0.5 on, a box usually counts as right.
- The threshold is your choice: few ghosts, or few missed objects.
- Non-maximum suppression keeps the best of many overlapping boxes.
- Average precision grades a detector over all thresholds.
- Check the box format first. Most bugs hide there.

## Further reading

- PyTorch, [Object detection finetuning tutorial](https://docs.pytorch.org/tutorials/intermediate/torchvision_tutorial.html): train a detector on your own photos.
- [COCO dataset](https://cocodataset.org/), and the paper by Tsung-Yi Lin and others (2014), [Microsoft COCO: common objects in context](https://arxiv.org/abs/1405.0312).
- Shaoqing Ren and others (2015), [Faster R-CNN](https://arxiv.org/abs/1506.01497).
- Joseph Redmon and others (2015), [You only look once](https://arxiv.org/abs/1506.02640): the first YOLO.
- Olaf Ronneberger and others (2015), [U-Net](https://arxiv.org/abs/1505.04597).
- Nicolas Carion and others (2020), [End-to-end object detection with transformers](https://arxiv.org/abs/2005.12872) (DETR).

Photos from [COCO](https://cocodataset.org/), all [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/): [desk](https://www.flickr.com/photos/mac-minimalist/4212612461/) by Michael Gorzka, [park](https://www.flickr.com/photos/24613361@N07/2516944023/) by Donelle, [street](https://www.flickr.com/photos/sgtransport/8195678412/) by SgTransport, [laptop](https://www.flickr.com/photos/78428166@N00/4845125160/) by Tony Alter, [pizza](https://www.flickr.com/photos/montage_man/3674288028/) by @joefoodie.

## Navigation

← Previous: [M12-05 Transfer learning](../05-transfer-learning-pretrained-models/) · ↑ [M12 Computer Vision](../) · Next: [M12-07 Visualising what CNNs learn](../07-visualizing-what-cnns-learn/) →
