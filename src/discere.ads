--  Discere: a small learning library for the Eternity Edition, modelled on
--  Candle (one concrete tensor type, a recorded graph for gradients, a thin
--  nn and optim layer on top) rather than Burn (generic backends), which
--  Ada would only make heavier. CPU, f32, row-major.
--
--  Discere.Shapes       shapes and index arithmetic (SPARK, proved)
--  Discere.Params       trainable parameters: value, gradient, optimiser state
--  Discere.Graph        tensors on a tape; forward ops and Backward
--  Discere.NN           Linear and Embedding layers, deterministic init
--  Discere.Optim        SGD and AdamW
package Discere with SPARK_Mode, Pure is

   subtype Real is Float;
   type Real_Array is array (Natural range <>) of Real;

   --  Shape limits: a dimension and a tensor's element count. They keep
   --  every index computation within Natural (proved in Discere.Shapes).
   Max_Dim   : constant := 2 ** 24;
   Max_Numel : constant := 2 ** 30;

end Discere;
