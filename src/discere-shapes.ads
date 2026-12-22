--  Shapes of 2-D tensors (a vector is 1 x N, a scalar 1 x 1) and the index
--  arithmetic every kernel uses. SPARK: gnatprove shows no overflow and no
--  index out of range, given the preconditions the graph checks.
package Discere.Shapes with SPARK_Mode, Pure is

   subtype Dim is Positive range 1 .. Max_Dim;

   type Shape is record
      Rows : Dim := 1;
      Cols : Dim := 1;
   end record;

   function Valid (S : Shape) return Boolean is
     (Long_Long_Integer (S.Rows) * Long_Long_Integer (S.Cols) <= Max_Numel);

   function Numel (S : Shape) return Positive is (S.Rows * S.Cols)
   with Pre => Valid (S),
        Post => Numel'Result <= Max_Numel;

   function Scalar return Shape is ((Rows => 1, Cols => 1));

   --  Row-major offset of (R, C), both from 0.
   function Offset (S : Shape; R, C : Natural) return Natural is (R * S.Cols + C)
   with Pre  => Valid (S) and then R < S.Rows and then C < S.Cols,
        Post => Offset'Result < Numel (S);

   --  A x B is defined when A's columns are B's rows.
   function Matmul_Ok (A, B : Shape) return Boolean is
     (A.Cols = B.Rows and then Valid (A) and then Valid (B)
      and then Valid ((Rows => A.Rows, Cols => B.Cols)));

   function Matmul_Shape (A, B : Shape) return Shape is
     ((Rows => A.Rows, Cols => B.Cols))
   with Pre => Matmul_Ok (A, B),
        Post => Valid (Matmul_Shape'Result);

   --  A row vector broadcast over every row of A.
   function Row_Ok (A, Row : Shape) return Boolean is
     (Row.Rows = 1 and then Row.Cols = A.Cols and then Valid (A));

   function Transposed (S : Shape) return Shape is ((Rows => S.Cols, Cols => S.Rows))
   with Pre => Valid (S),
        Post => Valid (Transposed'Result)
                and then Numel (Transposed'Result) = Numel (S);

end Discere.Shapes;
