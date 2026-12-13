# Architectures

## Paper CNN (Figure 4) with 10 output classes
Input 128 x 128 x 3, pixels scaled to [0, 1]. "valid" padding; ReLU inside Conv/Dense.

| # | Layer | Output shape | Params |
|--:|---|---|---:|
| 1 | Conv2D 200, 3x3 | 126x126x200 | 5,600 |
| 2 | BatchNorm | 126x126x200 | 800 |
| 3 | Conv2D 180, 3x3 | 124x124x180 | 324,180 |
| 4 | MaxPool 5x5, stride 5 | 24x24x180 | 0 |
| 5 | BatchNorm | 24x24x180 | 720 |
| 6 | Conv2D 140, 3x3 | 22x22x140 | 226,940 |
| 7 | BatchNorm | 22x22x140 | 560 |
| 8 | Conv2D 100, 3x3 | 20x20x100 | 126,100 |
| 9 | Conv2D 50, 3x3 | 18x18x50 | 45,050 |
| 10 | MaxPool 5x5, stride 5 | 3x3x50 | 0 |
| 11 | Flatten | 450 | 0 |
| 12 | Dense 180 | 180 | 81,180 |
| 13 | Dense 100 | 100 | 18,100 |
| 14 | Dense 50 | 50 | 5,050 |
| 15 | Dropout (rate 0.5, **assumed**) | 50 | 0 |
| 16 | Dense 10 + Softmax | 10 | 510 |

Total 834,790 parameters (1,040 non-trainable BatchNorm statistics). Numbers are produced by `models/architecture_spec.py` and checked by unit tests.

Compute note: layer 3 alone needs about 5 billion multiply-accumulates per image (124 x 124 x 180 x 9 x 200), so one forward pass is roughly 10 GFLOPs and training is about three times that. Activation maps for batch 32 occupy several GB. **A GPU is required in practice**; on a CPU 30 epochs would take many hours. If memory runs out, lower `--batch-size` (and document it as a deviation).

## Baseline CNN (ours, not from the paper)
Conv32-Pool -> Conv64-Pool -> Conv128-Pool (3x3, "same", ReLU, 2x2 pooling) -> GlobalAveragePooling -> Dense 64 -> Dropout 0.3 -> Dense 10 softmax. 102,154 parameters (about 8x fewer), no BatchNorm. Same split, preprocessing, optimiser, learning rate, batch size and epochs, so differences come from the architecture.

## Where the code lives
`models/architecture_spec.py` (layer data, shape and parameter maths, no TensorFlow), `models/builder.py` (spec -> Keras), `models/paper_cnn.py`, `models/baseline_cnn.py`.
