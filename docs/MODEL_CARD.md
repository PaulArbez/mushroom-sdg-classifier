# Model Card - Mushroom EfficientNet-B3 Classifier

## Model Overview

| Field | Value |
|-------|-------|
| **Architecture** | EfficientNet-B3 (pretrained on ImageNet) |
| **Framework** | PyTorch 2.x |
| **Task** | 50-class mushroom species image classification |
| **Input** | RGB image, 300×300 px, normalized with ImageNet statistics |
| **Output** | Softmax probability distribution over 50 species |
| **Final validation accuracy** | **86%** (1,500-sample val set) |
| **Macro F1-score** | 0.86 |

## Experiment History

Three successive versions were trained to progressively improve accuracy. Each version introduced one or more targeted changes based on the previous run's results.

| Version | Classes | Img/class (train) | Resolution | FT epochs | LR schedule | Val Acc |
|---------|---------|--------------------|------------|-----------|-------------|---------|
| v1 — initial | 30 | 50 | 224×224 | 5 | Fixed | 83% |
| v2 — more data | 50 | 100 | 224×224 | 5 | Fixed | 80% |
| **v3 — current** | **50** | **100** | **300×300** | **10** | **Cosine** | **86%** |

**v1 → v2**: scaling from 30 to 50 classes with double the images per class dropped accuracy from 83% to 80% — expected, as the task became harder (more species, more visual ambiguity). However, the model became significantly more useful in practice.

**v2 → v3**: three targeted improvements recovered and exceeded the original accuracy:
1. **300×300 input** — EfficientNet-B3's native resolution, providing more spatial detail for fine-grained texture discrimination.
2. **Cosine annealing LR scheduler** — prevents the optimizer from overshooting the optimum in later epochs.
3. **10 fine-tuning epochs** (up from 5) — the model was still improving at epoch 5; extending training captured the remaining gains.

## Training (v3 — current)

### Two-phase transfer learning

| Phase | Epochs | Layers trained | Optimizer | LR schedule |
|-------|--------|---------------|-----------|-------------|
| 1 - Head only | 5 | Classification head only | Adam, lr=1e-3 | Cosine (1e-3 → 0) |
| 2 - Fine-tuning | 10 | Last 3 backbone blocks + head | Adam, lr=1e-4 | Cosine (1e-4 → 0) |

- **Loss function**: Cross-Entropy
- **Batch size**: 32
- **Hardware**: Kaggle T4 GPU (~25 min total)

### Classification head

```
EfficientNet-B3 backbone (frozen / partially unfrozen)
    └── Dropout(p=0.3)
    └── Linear(1536 → 50)  [activation: Softmax at inference]
```

## Performance (v3)

### Per-class highlights (validation set, 30 samples/class)

| Species | F1 |
|---------|----|
| Xanthoria parietina | 0.94 |
| Hericium coralloides | 0.95 |
| Rhytisma acerinum | 0.97 |
| Trametes gibbosa | 0.72 |
| Daedaleopsis confragosa | 0.62 (was 0.49 in v2) |

### Known confusions

- **Daedaleopsis confragosa**: visually similar to other bracket fungi (*Trametes*, *Fomitopsis*) with overlapping colour and pore patterns — the most challenging class across all versions.
- **Parmelia sulcata ↔ Xanthoria parietina**: both foliose lichens with similar grey-green colouration.
- **Trametes gibbosa** (F1 0.72): bracket fungus with variable colouration, confused with *Trametes versicolor*.

## Intended Use

- Biodiversity monitoring and citizen science.
- Educational tool for identifying common mushroom species.
- Research baseline for fine-grained mushroom classification.

## Out-of-Scope Use

- Clinical or medical diagnosis.
- Solo determination of mushroom edibility for consumption - **always consult a professional mycologist**.

## Safety & Security Considerations

1. **Confidence threshold**: predictions below ~60% softmax confidence should trigger a warning rather than a species name. Never display a high-confidence prediction on an ambiguous image.
2. **Top-3 predictions**: display the three most likely species with their probabilities instead of a single answer, consistent with best practices from *Fungi Recognition: A Practical Use Case* (Sulc & Matas, 2019).
3. **Disclaimer**: the application must include a visible notice that AI-assisted identification does not replace expert mycological validation, especially before consumption.
4. **Model robustness**: the model has not been adversarially tested. It may be susceptible to distribution shift (unusual lighting, partial views, immature specimens).
5. **Scope limitation**: trained on 50 species; it will silently force any input into one of those 50 classes. Images of out-of-scope species will be misclassified with high confidence.

## Limitations

- Trained on a subset (5,000 images, 50 species) of a 100+ species dataset.
- Accuracy varies across species (range 49%–97% F1).
- No test-time augmentation or ensemble - a production system should use both.
