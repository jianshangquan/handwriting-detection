# MLP vs CNN

## MLP (previous model)

An **MLP** (Multi-Layer Perceptron) is a stack of fully connected linear layers. In the first version of this project, each handwritten digit image was resized (for example to 100×100), converted to grayscale, and then **flattened** into one long vector of pixel values — about 10 000 numbers for a 100×100 image.

That vector was fed into layers like `Linear → ReLU → Linear → ReLU → Linear`, ending with 10 outputs (one score per digit `0–9`). Every output unit is connected to every input value, so the network can only learn by reweighting individual pixels. It has **no built-in idea** that two neighboring pixels belong to the same stroke, or that a loop and a vertical line form different digit shapes.

Because handwriting is defined by **spatial structure** (curves, junctions, relative positions), a flattened MLP has to rediscover those patterns from scratch, using many more parameters and much more data. In practice, training loss stayed close to random guessing (`ln(10) ≈ 2.30`), and accuracy plateaued around **15–17%** — barely better than chance for 10 classes. More epochs alone did not fix this; the architecture was a poor match for the problem.

### Example: why “100×100 → 10 000 inputs” fails

Suppose each image is **100×100** pixels. You flatten it:

```text
[row0_col0, row0_col1, ..., row0_col99,
 row1_col0, ...                         ,
 ...
 row99_col99]
→ 10 000 numbers → 10 000 input neurons
```

That step is valid numerically, but it **throws away geometry**:

1. **Neighbors become strangers**  
   Pixel `(50, 50)` and `(50, 51)` are next to each other on the page, but after flatten they are just two unrelated positions in a length-10 000 list. The MLP does not know they were adjacent unless it learns that from data.

2. **The same digit can land on different pixels**  
   A handwritten `7` shifted a few pixels left/right changes thousands of input values. A CNN filter can still fire on the stroke; an MLP sees an almost entirely different 10 000-vector and must relearn the pattern for every position.

3. **Too many weights, too little structure**  
   First layer alone: `Linear(10000 → 100)` already has about **1 000 000** weights (`10000×100`). With only a small set of images (even hundreds or a few thousand), the model can memorize noise instead of learning “a 7 is a crossbar + diagonal,” so it generalizes poorly.

4. **What you wanted the net to learn is spatial**  
   Digits are defined by shapes (“closed loop”, “open top”, “vertical stem”). Flattening forces the MLP to rediscover space pixel-by-pixel. That is possible in theory with huge data and capacity, but it is the hard way — which is why loss stayed near chance.

So: flattening to 10 000 neurons is not a “wrong formula”; it is a **weak representation** for images. The method fails because the model never gets “this is a 2D drawing” as a prior — only a bag of intensities.

### What if we add more MLP layers / a bigger structure?

Stacking more `Linear → ReLU` layers (deeper/wider MLP) can help a little: deeper nets can compose more complex functions. But **depth does not put the grid back**.

- After flatten, every layer still only sees a **1D bag of numbers**. Extra layers do not magically know that index `5050` was next to `5051` on the page.
- More layers usually means **even more parameters**, so with limited images you overfit faster unless you add strong regularization and a lot of data.
- In theory, a huge MLP with enough data can approximate a CNN (universal approximation). In practice, for handwriting, that is wasteful: you are asking the net to **relearn locality from scratch**, while a CNN **builds locality into the architecture** (shared filters over neighborhoods).

So: “more MLP layers” ≠ “better image model.” The useful “structure” for digits is **spatial** (convolution / local receptive fields), not just a taller stack of dense layers. That is why we switched to a CNN instead of making the MLP deeper.

## CNN (current model)

A **CNN** (Convolutional Neural Network) keeps the image as a **2D grid** (here `1×64×64`: one grayscale channel, height 64, width 64). Instead of connecting every pixel to every neuron, it slides small filters (convolutions) across the image. Early filters tend to pick up local cues — edges, ink thickness, small arcs. Deeper layers combine those into larger structures such as loops or open ends.

**Pooling** reduces the spatial size while keeping the strongest signals, so the network becomes less sensitive to exact pixel position. After several conv/pool stages, an adaptive pool produces a fixed-size feature map, which a small fully connected head turns into 10 class scores.

This matches how digits are written: meaning lives in **local stroke patterns and their layout**, not in a bag of independent pixel intensities. The same training objective (cross-entropy) is used, but learning is much more efficient.

## Structure: MLP vs CNN (side by side)

Structure here means **how layers are wired**, not only how many layers you stack.

### MLP structure (old)

```text
image 100×100
    ↓ flatten  (throws away H×W layout)
vector (10000,)
    ↓ Linear(10000 → 100) + ReLU     ← every input ↔ every neuron
    ↓ Linear(100 → 100) + ReLU       ← still 1D only
    ↓ Linear(100 → 10)
logits (10,)   → digit 0–9
```

- **Shape of data:** always a 1D vector after the first step.
- **Connections:** dense — full links between layers.
- **Reuse:** none — a stroke pattern at the top-left needs different weights than the same stroke at the bottom-right.
- **Built-in prior:** almost none about images.

### CNN structure (current `model.py`)

```text
image (1×64×64)                         ← keep height × width
    ↓ Conv2d(1→32, 3×3) + ReLU          ← local 3×3 filters
    ↓ MaxPool2d(2)                      ← 32×32
    ↓ Conv2d(32→64, 3×3) + ReLU
    ↓ MaxPool2d(2)                      ← 16×16
    ↓ Conv2d(64→128, 3×3) + ReLU
    ↓ AdaptiveAvgPool2d(4×4)            ← 128×4×4 features
    ↓ Flatten → Linear(2048→128) + ReLU + Dropout
    ↓ Linear(128→10)
logits (10,)   → digit 0–9
```

- **Shape of data:** stays 2D (then a small feature map) until the classifier head.
- **Connections:** local — each filter looks at a neighborhood.
- **Reuse:** the same filter weights slide over the whole image (translation-friendly).
- **Built-in prior:** locality + hierarchy (edges → parts → digit-like shapes).

### What “more structure” really means

| Kind of structure | MLP | CNN |
|--|-----|-----|
| Deeper stack of layers | Possible | Possible |
| Keep image grid (H×W) | Lost at flatten | Kept |
| Local receptive field | No | Yes (e.g. 3×3) |
| Weight sharing across space | No | Yes (same filter everywhere) |
| Hierarchy of features | Weak / must learn | Encouraged by conv + pool |
| Parameters for images | Huge first layer | Much fewer for similar power |

Increasing MLP depth only adds **vertical** structure (more transforms on a vector).  
Increasing CNN structure adds **spatial** structure (how pixels relate on the page) — that is the difference that matters for handwriting.

## Quick comparison

| | MLP | CNN |
|--|-----|-----|
| Input | Flat vector of all pixels | 2D grayscale image |
| Core ops | Dense matrix multiply | Convolution over local neighborhoods |
| Inductive bias | None about space | Locality and translation-friendly filters |
| What it sees | Bag of pixels | Local stroke patterns → digit shapes |
| Fit for digits | Poor; stalled near chance | Much better for handwriting |

Same task and loss; the CNN is structured to respect the geometry of handwritten digits.
