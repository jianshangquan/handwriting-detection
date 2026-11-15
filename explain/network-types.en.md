# Types of Neural Networks

There is **no single fixed number** of neural network types — researchers keep inventing new ones. In practice, most models belong to a few **major families**. Below are the common ones you will meet first.

## 1. Feedforward / MLP (Multi-Layer Perceptron)

- Layers: fully connected (`Linear`) stacks
- Data flow: input → hidden → output (no loops)
- Good for: tabular data, simple vectors
- Weak for: raw images/text unless heavily preprocessed
- **Used in this project (old model):** flattened image → MLP

## 2. CNN (Convolutional Neural Network)

- Layers: convolution, pooling, then a small classifier
- Idea: local filters + weight sharing on 2D/3D grids
- Good for: images, handwriting, vision
- **Used in this project (current model):** `1×64×64` character images → CNN → 62 classes

## 3. RNN (Recurrent Neural Network)

- Layers: hidden state that updates over time steps
- Idea: memory of previous steps (sequence)
- Good for: short sequences, older NLP/speech pipelines
- Variants: vanilla RNN, **LSTM**, **GRU** (better long-term memory)

## 4. Transformer / Attention networks

- Layers: self-attention + feedforward blocks
- Idea: every token can look at every other token
- Good for: language, and also vision (ViT), multimodal models
- Basis of modern LLMs (GPT-style models)

## 5. Autoencoder / Encoder–Decoder

- Structure: compress input → latent code → reconstruct (or decode)
- Good for: compression, denoising, anomaly detection
- Related: VAE (variational autoencoder)

## 6. Generative models (examples)

Not one architecture, but a goal — generate new samples:

| Type | Idea |
|------|------|
| **GAN** | Generator vs discriminator |
| **Diffusion** | Denoise step-by-step into an image/audio |
| **Autoregressive** | Predict next token/pixel (often Transformer-based) |

## 7. Graph Neural Network (GNN)

- Input: nodes + edges (graphs)
- Good for: molecules, social networks, knowledge graphs

## 8. Hybrid / specialized nets

Many real systems mix families, for example:

- CNN + RNN (video)
- CNN + Transformer (vision-language)
- MLP heads on top of CNN/Transformer features

## Quick map for this handwriting project

| Need | Typical choice |
|------|----------------|
| Classify a single character image | **CNN** (what we use now) |
| Flatten pixels and use dense layers | **MLP** (what we tried first; weaker here) |
| Read a whole line of text as a sequence | CNN/Transformer features + sequence model |
| Generate new handwriting images | GAN / Diffusion (different task) |

**Bottom line:** think in **families** (MLP, CNN, RNN/LSTM, Transformer, …), not a closed count. For this dataset of character images, **CNN** is the natural fit.

---

#
