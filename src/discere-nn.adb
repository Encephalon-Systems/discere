with Ada.Numerics.Elementary_Functions; use Ada.Numerics.Elementary_Functions;
with Discere.Shapes; use Discere.Shapes;

package body Discere.NN is

   --  A 48-bit linear congruential generator (drand48's constants): plain,
   --  portable, and the same sequence on every machine.
   --  Unsigned_64 wraps mod 2**64, and 2**48 divides 2**64, so the result
   --  mod 2**48 is exact.
   function Uniform (Gen : in out Generator; Bound : Real) return Real is
      use type Interfaces.Unsigned_64;
      Mask : constant Interfaces.Unsigned_64 := 2 ** 48 - 1;
   begin
      Gen.State := (Gen.State * 16#5DEECE66D# + 16#B#) and Mask;
      return Bound * (2.0 * Real (Long_Float (Gen.State) / 2.0 ** 48) - 1.0);
   end Uniform;

   function Fill (Gen : in out Generator; N : Positive; Bound : Real) return Real_Array is
      X : Real_Array (0 .. N - 1);
   begin
      for V of X loop
         V := Uniform (Gen, Bound);
      end loop;
      return X;
   end Fill;

   function New_Linear
     (St : in out Store; Gen : in out Generator; In_Dim, Out_Dim : Positive) return Linear
   is
      K  : constant Real := 1.0 / Sqrt (Real (In_Dim));
      SW : constant Shape := (Rows => In_Dim, Cols => Out_Dim);
      SB : constant Shape := (Rows => 1, Cols => Out_Dim);
      W  : constant Param_Id := Add (St, SW, Fill (Gen, Numel (SW), K));
      B  : constant Param_Id := Add (St, SB, Fill (Gen, Out_Dim, K));
   begin
      return (W => W, B => B);
   end New_Linear;

   function Forward (L : Linear; G : in out Graph.Tape; St : Store; X : Tensor) return Tensor is
      W : constant Tensor := Var (G, St, L.W);
      B : constant Tensor := Var (G, St, L.B);
   begin
      return Add_Row (G, Matmul (G, X, W), B);
   end Forward;

   function New_Embedding
     (St : in out Store; Gen : in out Generator; Vocab, Dim : Positive) return Embedding
   is
      S : constant Shape := (Rows => Vocab, Cols => Dim);
   begin
      return (Table => Add (St, S, Fill (Gen, Numel (S), 1.0)));
   end New_Embedding;

   function Forward
     (E : Embedding; G : in out Graph.Tape; St : Store; Ids : Index_Array) return Tensor is
     (Graph.Embedding (G, St, E.Table, Ids));

end Discere.NN;
