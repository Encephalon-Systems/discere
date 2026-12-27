--  Tensors on a tape, Candle-style: every op computes its value now and
--  records how it was made; Backward walks the tape in reverse and
--  accumulates gradients, into parameters' Grad for Param nodes. Clear the
--  graph after each step; parameters live in a Params.Store.
--
--  All tensors are 2-D (Discere.Shapes). A shape mismatch raises
--  Shape_Error at the op, naming it, before any value is computed.
with Ada.Containers.Vectors;
with Discere.Params;
with Discere.Shapes; use Discere.Shapes;

package Discere.Graph is

   Shape_Error : exception;

   type Tensor is private;
   type Tape is limited private;

   type Index_Array is array (Natural range <>) of Natural;

   --  Leaves: data, and a trainable parameter (Candle's Var).
   function Input (G : in out Tape; S : Shape; X : Real_Array) return Tensor;
   function Var (G : in out Tape; St : Params.Store; P : Params.Param_Id) return Tensor;

   --  Elementwise, same shape.
   function Add (G : in out Tape; A, B : Tensor) return Tensor;
   function Sub (G : in out Tape; A, B : Tensor) return Tensor;
   function Mul (G : in out Tape; A, B : Tensor) return Tensor;
   --  A + Row, Row (1 x Cols) added to every row of A.
   function Add_Row (G : in out Tape; A, Row : Tensor) return Tensor;
   function Scale (G : in out Tape; A : Tensor; C : Real) return Tensor;
   function Matmul (G : in out Tape; A, B : Tensor) return Tensor;
   function Transpose (G : in out Tape; A : Tensor) return Tensor;

   function Relu (G : in out Tape; A : Tensor) return Tensor;
   function Tanh (G : in out Tape; A : Tensor) return Tensor;
   function Sigmoid (G : in out Tape; A : Tensor) return Tensor;
   function Gelu (G : in out Tape; A : Tensor) return Tensor;   --  tanh form

   function Sum (G : in out Tape; A : Tensor) return Tensor;    --  to 1 x 1
   function Mean (G : in out Tape; A : Tensor) return Tensor;   --  to 1 x 1
   function Log_Softmax (G : in out Tape; A : Tensor) return Tensor;  --  per row

   --  Mean over rows of -log softmax (A) (row, Targets (row)): 1 x 1.
   function Cross_Entropy
     (G : in out Tape; Logits : Tensor; Targets : Index_Array) return Tensor;

   --  The pieces of a transformer block.
   --  Per row, (A - mean) / sqrt (variance + Eps), the variance biased (over
   --  the row, as layer norm takes it). Mul_Row and Add_Row then give a
   --  layer norm: Add_Row (Mul_Row (Normalize (X), Gamma), Beta).
   function Normalize (G : in out Tape; A : Tensor; Eps : Real := 1.0E-5) return Tensor;
   --  A * Row elementwise, Row (1 x Cols) multiplying every row of A.
   function Mul_Row (G : in out Tape; A, Row : Tensor) return Tensor;
   function Softmax (G : in out Tape; A : Tensor) return Tensor;   --  per row
   --  Columns From .. From + Count - 1 of A (an attention head's slice).
   function Slice_Cols (G : in out Tape; A : Tensor; From, Count : Natural) return Tensor;
   --  Rows From .. From + Count - 1 of A (the positions a loss counts).
   function Slice_Rows (G : in out Tape; A : Tensor; From, Count : Natural) return Tensor;
   --  A and B side by side (heads joined): Rows x (A.Cols + B.Cols).
   function Concat_Cols (G : in out Tape; A, B : Tensor) return Tensor;

   --  Rows Ids of the parameter table P: Ids'Length x Cols.
   function Embedding
     (G : in out Tape; St : Params.Store; P : Params.Param_Id; Ids : Index_Array)
      return Tensor;

   --  Reading.
   function Shape_Of (G : Tape; T : Tensor) return Shape;
   function Value (G : Tape; T : Tensor) return Real_Array;
   function Item (G : Tape; T : Tensor) return Real;   --  a 1 x 1 tensor's value
   function Grad (G : Tape; T : Tensor) return Real_Array;

   --  Gradients of the 1 x 1 tensor Loss with respect to every node from
   --  which a parameter is reached, accumulated (+=) into the parameters'
   --  gradients in St. Other nodes (an Input, and ops on Inputs alone) are
   --  skipped, and Grad reads zeros for them.
   procedure Backward (G : in out Tape; Loss : Tensor; St : in out Params.Store);

   --  Forget every node (free their storage). Tensors from before are dead.
   procedure Clear (G : in out Tape);

   function Size (G : Tape) return Natural;

private

   type Op is
     (Leaf, Param_Leaf, Op_Add, Op_Sub, Op_Mul, Op_Add_Row, Op_Scale, Op_Matmul,
      Op_Transpose, Op_Relu, Op_Tanh, Op_Sigmoid, Op_Gelu, Op_Sum, Op_Mean,
      Op_Log_Softmax, Op_Cross_Entropy, Op_Embedding, Op_Normalize, Op_Mul_Row,
      Op_Softmax, Op_Slice_Cols, Op_Slice_Rows, Op_Concat_Cols);

   subtype Node_Id is Positive;

   type Tensor is record
      Id : Natural := 0;   --  0: no tensor
   end record;

   type Index_Access is access Index_Array;

   type Node is record
      Kind   : Op := Leaf;
      A, B   : Natural := 0;
      P      : Natural := 0;   --  parameter (Param_Leaf, Op_Embedding); first row or column (slices)
      C      : Real := 0.0;
      S      : Shape;
      Value  : Params.Real_Access;
      Grad   : Params.Real_Access;
      Ids    : Index_Access;   --  targets or embedding ids
      Aux    : Params.Real_Access;   --  saved forward data (softmax; 1/std per row)
      Needs  : Boolean := False;     --  a parameter is reached from here (Push sets it)
   end record;

   package Node_Vectors is new Ada.Containers.Vectors (Node_Id, Node);

   type Tape is limited record
      Nodes : Node_Vectors.Vector;
   end record;

end Discere.Graph;
