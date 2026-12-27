# Discere

Discere ("to learn") is a small machine-learning library in Ada, with its
index arithmetic proved in SPARK. It is part of Encephalon's Eternity
Edition, where it replaces the Rust library Burn.

It is modelled on [Candle](https://github.com/huggingface/candle) rather
than [Burn](https://github.com/tracel-ai/burn). Candle has one concrete
tensor type, a recorded graph for gradients, and thin layer and optimiser
packages on top. Burn's strength is its generic backends, built on Rust
traits; that does not carry over to Ada and would only add weight.

Discere runs on the CPU, in f32, with 2-D row-major tensors, on half the
machine's physical cores (at least one thread): six cores, three threads.

## Packages

| Package | What it holds |
|---|---|
| `Discere.Shapes` | Shapes, element counts and row-major offsets. SPARK: 18 checks proved, so no overflow and no index outside a tensor. |
| `Discere.Params` | Trainable parameters: value, gradient and AdamW's moments, in a `Store` that outlives each step's tape. |
| `Discere.Graph` | `Tensor`s on a `Tape`. Every op computes its value at once and records how it was made. `Backward` accumulates gradients, adding parameters' gradients into the `Store`; nodes from which no parameter is reached get none. |
| `Discere.NN` | `Linear` and `Embedding` layers, with deterministic initialisation from a seeded generator. |
| `Discere.Optim` | SGD, and AdamW with decoupled weight decay and bias correction. |
| `Discere.Persist` | Saving and restoring what a `Store` has learned, to resume training exactly. |
| `Discere.Parallel` | The thread count and `For_Each`, which splits a range of rows across threads. |

Ops: `Input`, `Var`, `Add`, `Sub`, `Mul`, `Add_Row` (broadcast bias),
`Scale`, `Matmul`, `Transpose`, `Relu`, `Tanh`, `Sigmoid`, `Gelu`, `Sum`,
`Mean`, `Log_Softmax`, `Cross_Entropy`, `Embedding`, and for a transformer
`Normalize` (layer normalisation without gain), `Mul_Row` (broadcast gain),
`Softmax`, `Slice_Cols`, `Slice_Rows` and `Concat_Cols`. A shape mismatch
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

## Saving what was learned

`Discere.Persist` writes a `Store`'s values, AdamW's two moments and the
step count. That is everything needed to resume training exactly; gradients
are not saved, because every step rebuilds them. The format is portable
(little-endian integers and IEEE single-precision values). A save goes to a
temporary file first and is then renamed into place, so a crash during a
save leaves the previous file intact.

```ada
S : Saver := Open ("runs/model", Per_Session);
...
Save (S, Model);                     --  as often as wanted during the session

--  Next time: build the same model, then
Load (Model, Latest ("runs/model"));
```

| Mode | Files |
|---|---|
| `Overwrite` | One file, `model.dsc`, rewritten at every save |
| `Per_Session` | One file per session, `model-0001.dsc`, `model-0002.dsc`, ...; each save in a session rewrites that session's file |
| `Per_Save` | A new numbered file at every save, so every one is kept |

`Load` needs a `Store` built with the same parameters in the same order and
shapes. If the file does not match, it raises `Format_Error` and leaves the
store as it was.

## Tests

```sh
alr build && bin/test_discere     # or: gprbuild -P discere.gpr
gnatprove -P discere.gpr --level=2 -u discere-shapes.ads
```

There are 51 tests:

- every op's gradient against central finite differences (worst error
  below 10⁻⁴);
- a layer norm and causal attention built from them, checked the same way;
- learning beside frozen weights (`Input` leaves), as an adapter learns:
  the parameters' gradients checked the same way, and no gradient for the
  frozen weight;
- shape errors;
- XOR, learned 4/4 in 300 AdamW steps;
- a next-token table, built from an embedding, a linear layer and
  cross-entropy (loss 1.95 → 0.0015);
- saving and loading: restored exactly, training resumes bit for bit,
  wrong shapes and truncated or foreign files refused, and each of the
  three ways of keeping saves;
- threads: the count (half the physical cores, at least one), and one
  thread and many giving the same bits.

A deliberately wrong tanh derivative fails three of them; skipping the
restore of one AdamW moment fails three of the persistence tests.

Floating-point kernels are plain Ada. Proving them free of float overflow
would need bounds on the data, which training does not have. The tests are
built with `-gnata`, so every `Offset` precondition is also checked at run
time, except in the matrix product's three loops, which compute each row's
start once (see Speed); Ada's own index checks still guard every access.

## Speed

Forward and backward through three adapter layers at Intellectus's sizes
(64 rows, 576 by 1,536 frozen weights, rank-8 adapters), six threads: 0.75 s
before these two changes, 0.13 s after, with the gradients' bits unchanged:

- `Backward` skips every node from which no parameter is reached, and a
  product computes no gradient for an input that needs none. Beside frozen
  weights that gradient was a third of each product's work, computed and
  never read (0.75 s to 0.47 s).
- The product's loops compute each row's start once instead of calling
  `Offset`, with its checked contract, for every element; the inner loops
  are then plain arrays, which GCC vectorises (0.47 s to 0.13 s). The
  backward pass for the left input keeps one row of sums side by side over
  the right input transposed, so each sum still adds the same terms in the
  same order.

`-O3` and `-march=native` gain nothing on top, so the library stays at
`-O2`, and its builds run on any x86-64 processor.

## Not yet

- 3-D tensors and batched attention, which Sermo needs
- layer norm
- loading Sermo's weights

## Licence

MIT. See [LICENSE](LICENSE).

## Threads

`Discere.Parallel.Threads` is half the physical cores, rounded down, and at
least 1: on six cores, three threads; on one core, one. Physical cores are
counted from Linux's CPU topology (`/sys/devices/system/cpu`), so a core's
second hardware thread does not count twice; elsewhere the count falls back
to the processors the runtime sees. `Set_Threads` overrides it.

Matrix products, softmax, cross-entropy and the elementwise functions split
their rows across those threads, forward and backward. Each thread writes
only its own rows, and every sum adds its terms in the same order as on one
thread, so the results are the same bits whatever the thread count (the
tests check this). Work too small to repay a thread (`Min_Work`) stays on
the calling thread. An exception in any part is raised in the caller once
every part has stopped.
