--  Layers, as in candle_nn: a layer owns parameter ids in a Store and
--  applies itself on a graph. Initialisation is deterministic (a seeded
--  generator), so a run can be reproduced exactly.
with Interfaces;
with Discere.Graph;  use Discere.Graph;
with Discere.Params; use Discere.Params;

package Discere.NN is

   type Generator is record
      State : Interfaces.Unsigned_64 := 16#2545F491#;
   end record;

   --  Uniform in [-Bound, Bound].
   function Uniform (Gen : in out Generator; Bound : Real) return Real;

   type Linear is record
      W : Param_Id := 1;   --  In x Out
      B : Param_Id := 1;   --  1 x Out
   end record;

   --  Weights and bias uniform in +-1/sqrt(In), as candle_nn's linear.
   function New_Linear
     (St : in out Store; Gen : in out Generator; In_Dim, Out_Dim : Positive) return Linear;

   --  X (Rows x In) W + B.
   function Forward (L : Linear; G : in out Graph.Tape; St : Store; X : Tensor) return Tensor;

   type Embedding is record
      Table : Param_Id := 1;   --  Vocab x Dim
   end record;

   --  Entries uniform in +-1 (candle_nn uses a normal; uniform keeps the
   --  generator simple and the scale is what matters).
   function New_Embedding
     (St : in out Store; Gen : in out Generator; Vocab, Dim : Positive) return Embedding;

   function Forward
     (E : Embedding; G : in out Graph.Tape; St : Store; Ids : Index_Array) return Tensor;

end Discere.NN;
