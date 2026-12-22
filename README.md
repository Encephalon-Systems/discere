# Discere

Discere ("to learn") is a small machine-learning library in Ada, with its
index arithmetic proved in SPARK. It is part of Encephalon's Eternity
Edition, where it replaces the Rust library Burn.

It is modelled on [Candle](https://github.com/huggingface/candle) rather
than [Burn](https://github.com/tracel-ai/burn). Candle has one concrete
tensor type, a recorded graph for gradients, and thin layer and optimiser
packages on top. Burn's strength is its generic backends, built on Rust
traits; that does not carry over to Ada and would only add weight.

Discere runs on the CPU, in f32, with 2-D row-major tensors.

## Packages

| Package | What it holds |
|---|---|
| `Discere.Shapes` | Shapes, element counts and row-major offsets. SPARK: 18 checks proved, so no overflow and no index outside a tensor. |
| `Discere.Params` | Trainable parameters: value, gradient and AdamW's moments, in a `Store` that outlives each step's tape. |
| `Discere.Graph` | `Tensor`s on a `Tape`. Every op computes its value at once and records how it was made. `Backward` accumulates gradients, adding parameters' gradients into the `Store`. |
| `Discere.NN` | `Linear` and `Embedding` layers, with deterministic initialisation from a seeded generator. |
| `Discere.Optim` | SGD, and AdamW with decoupled weight decay and bias correction. |

Ops: `Input`, `Var`, `Add`, `Sub`, `Mul`, `Add_Row` (broadcast bias),
`Scale`, `Matmul`, `Transpose`, `Relu`, `Tanh`, `Sigmoid`, `Gelu`, `Sum`,
`Mean`, `Log_Softmax`, `Cross_Entropy` and `Embedding`. A shape mismatch
raises `Shape_Error` at the op that caused it.

## Example

```ada
Model : Store;
Init  : Discere.NN.Generator;
L1    : constant Linear := New_Linear (Model, Init, 2, 8);
L2    : constant Linear := New_Linear (Model, Init, 8, 2);
Opt   : constant AdamW := (Learning_Rate => 0.05, Weight_Decay => 0.0, others => <>);
...
G      : Tape;
Hidden : constant Tensor := Tanh (G, Forward (L1, G, Model, Input (G, (4, 2), X)));
Loss   : constant Tensor := Cross_Entropy (G, Forward (L2, G, Model, Hidden), Y);
Zero_Grad (Model);
Backward (G, Loss, Model);
Step (Opt, Model);
Clear (G);
```

## Tests

```sh
alr build && bin/test_discere     # or: gprbuild -P discere.gpr
gnatprove -P discere.gpr --level=2 -u discere-shapes.ads
```

There are 21 tests:

- every op's gradient against central finite differences (worst error
  below 10⁻⁴);
- shape errors;
- XOR, learned 4/4 in 300 AdamW steps;
- a next-token table, built from an embedding, a linear layer and
  cross-entropy (loss 1.95 → 0.0015).

A deliberately wrong tanh derivative fails three of them.

Floating-point kernels are plain Ada. Proving them free of float overflow
would need bounds on the data, which training does not have. The tests are
built with `-gnata`, so every `Offset` precondition is also checked at run
time.

## Not yet

- 3-D tensors and batched attention, which Sermo needs
- layer norm
- loading Sermo's weights
- multithreading

## Licence

MIT. See [LICENSE](LICENSE).
