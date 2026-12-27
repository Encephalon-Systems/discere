with Ada.Numerics.Elementary_Functions; use Ada.Numerics.Elementary_Functions;
with Ada.Unchecked_Deallocation;
with Discere.Parallel;

package body Discere.Graph is

   use type Params.Real_Access;

   procedure Free is new Ada.Unchecked_Deallocation (Real_Array, Params.Real_Access);
   procedure Free is new Ada.Unchecked_Deallocation (Index_Array, Index_Access);

   Sqrt_2_Over_Pi : constant Real := 0.797_884_56;
   Gelu_K         : constant Real := 0.044_715;

   function Zeros (N : Positive) return Params.Real_Access is
     (new Real_Array'[0 .. N - 1 => 0.0]);

   --  A node needs a gradient when a parameter is reached from it: a
   --  parameter, an embedding (its table is one), or an op with such an
   --  input. Backward skips every other node, and an op computes no
   --  gradient for an input that needs none: in learning beside frozen
   --  weights (Input leaves), the gradient of those weights was a third of
   --  every Matmul's work, computed and never read.
   function Push (G : in out Tape; N : Node) return Tensor is
      M : Node := N;
   begin
      M.Needs := N.Kind in Param_Leaf | Op_Embedding
        or else (N.Kind /= Leaf and then N.A in 1 .. G.Nodes.Last_Index and then G.Nodes (N.A).Needs)
        or else (N.Kind /= Leaf and then N.B in 1 .. G.Nodes.Last_Index and then G.Nodes (N.B).Needs);
      G.Nodes.Append (M);
      return (Id => G.Nodes.Last_Index);
   end Push;

   procedure Check (G : Tape; T : Tensor; What : String) is
   begin
      if T.Id = 0 or else T.Id > G.Nodes.Last_Index then
         raise Shape_Error with What & ": not a tensor of this graph";
      end if;
   end Check;

   function Node_Of (G : Tape; T : Tensor) return Node is (G.Nodes (T.Id));

   function Shape_Of (G : Tape; T : Tensor) return Shape is (G.Nodes (T.Id).S);

   function Value (G : Tape; T : Tensor) return Real_Array is (G.Nodes (T.Id).Value.all);

   function Item (G : Tape; T : Tensor) return Real is
   begin
      if G.Nodes (T.Id).S /= Scalar then
         raise Shape_Error with "Item: not 1 x 1";
      end if;
      return G.Nodes (T.Id).Value (0);
   end Item;

   function Grad (G : Tape; T : Tensor) return Real_Array is
   begin
      if G.Nodes (T.Id).Grad = null then
         return [0 .. Numel (G.Nodes (T.Id).S) - 1 => 0.0];
      end if;
      return G.Nodes (T.Id).Grad.all;
   end Grad;

   function Size (G : Tape) return Natural is (Natural (G.Nodes.Length));

   ---------------------------------------------------------------- leaves

   function Input (G : in out Tape; S : Shape; X : Real_Array) return Tensor is
   begin
      if not Valid (S) or else X'Length /= Numel (S) then
         raise Shape_Error with "Input: data does not fill the shape";
      end if;
      declare
         V : constant Params.Real_Access := Zeros (Numel (S));
      begin
         V.all := X;
         return Push (G, (Kind => Leaf, S => S, Value => V, others => <>));
      end;
   end Input;

   function Var (G : in out Tape; St : Params.Store; P : Params.Param_Id) return Tensor is
      S : constant Shape := Params.Shape_Of (St, P);
      V : constant Params.Real_Access := Zeros (Numel (S));
   begin
      V.all := Params.Value (St, P);
      return Push (G, (Kind => Param_Leaf, P => P, S => S, Value => V, others => <>));
   end Var;

   ----------------------------------------------------------- elementwise

   function Binary (G : in out Tape; K : Op; A, B : Tensor; What : String) return Tensor is
   begin
      Check (G, A, What);
      Check (G, B, What);
      declare
         NA : constant Node := Node_Of (G, A);
         NB : constant Node := Node_Of (G, B);
         V  : Params.Real_Access;
      begin
         if NA.S /= NB.S then
            raise Shape_Error with What & ": shapes differ";
         end if;
         V := Zeros (Numel (NA.S));
         for I in V'Range loop
            V (I) := (case K is
                         when Op_Add => NA.Value (I) + NB.Value (I),
                         when Op_Sub => NA.Value (I) - NB.Value (I),
                         when others => NA.Value (I) * NB.Value (I));
         end loop;
         return Push (G, (Kind => K, A => A.Id, B => B.Id, S => NA.S, Value => V, others => <>));
      end;
   end Binary;

   function Add (G : in out Tape; A, B : Tensor) return Tensor is (Binary (G, Op_Add, A, B, "Add"));
   function Sub (G : in out Tape; A, B : Tensor) return Tensor is (Binary (G, Op_Sub, A, B, "Sub"));
   function Mul (G : in out Tape; A, B : Tensor) return Tensor is (Binary (G, Op_Mul, A, B, "Mul"));

   function Add_Row (G : in out Tape; A, Row : Tensor) return Tensor is
   begin
      Check (G, A, "Add_Row");
      Check (G, Row, "Add_Row");
      declare
         NA : constant Node := Node_Of (G, A);
         NR : constant Node := Node_Of (G, Row);
         V  : Params.Real_Access;
      begin
         if not Row_Ok (NA.S, NR.S) then
            raise Shape_Error with "Add_Row: the row is not 1 x Cols";
         end if;
         V := Zeros (Numel (NA.S));
         for R in 0 .. NA.S.Rows - 1 loop
            for C in 0 .. NA.S.Cols - 1 loop
               V (Offset (NA.S, R, C)) := NA.Value (Offset (NA.S, R, C)) + NR.Value (C);
            end loop;
         end loop;
         return Push (G, (Kind => Op_Add_Row, A => A.Id, B => Row.Id, S => NA.S, Value => V, others => <>));
      end;
   end Add_Row;

   function Unary (G : in out Tape; K : Op; A : Tensor; C : Real := 0.0) return Tensor is
   begin
      Check (G, A, Op'Image (K));
      declare
         NA : constant Node := Node_Of (G, A);
         V  : constant Params.Real_Access := Zeros (Numel (NA.S));

         procedure Part (Lo, Hi : Natural) is
         begin
            for I in Lo .. Hi loop
               declare
                  X : constant Real := NA.Value (I);
               begin
                  V (I) := (case K is
                     when Op_Scale   => C * X,
                     when Op_Relu    => Real'Max (X, 0.0),
                     when Op_Tanh    => Tanh (X),
                     when Op_Sigmoid => 1.0 / (1.0 + Exp (-X)),
                     when others     => 0.5 * X * (1.0 + Tanh (Sqrt_2_Over_Pi * (X + Gelu_K * X ** 3))));
               end;
            end loop;
         end Part;
      begin
         Parallel.For_Each (V'First, V'Last, Part'Access, Per_Item => (if K in Op_Scale | Op_Relu then 1 else 32));
         return Push (G, (Kind => K, A => A.Id, C => C, S => NA.S, Value => V, others => <>));
      end;
   end Unary;

   function Scale (G : in out Tape; A : Tensor; C : Real) return Tensor is (Unary (G, Op_Scale, A, C));
   function Relu (G : in out Tape; A : Tensor) return Tensor is (Unary (G, Op_Relu, A));
   function Tanh (G : in out Tape; A : Tensor) return Tensor is (Unary (G, Op_Tanh, A));
   function Sigmoid (G : in out Tape; A : Tensor) return Tensor is (Unary (G, Op_Sigmoid, A));
   function Gelu (G : in out Tape; A : Tensor) return Tensor is (Unary (G, Op_Gelu, A));

   ---------------------------------------------------------------- matmul

   function Matmul (G : in out Tape; A, B : Tensor) return Tensor is
   begin
      Check (G, A, "Matmul");
      Check (G, B, "Matmul");
      declare
         NA : constant Node := Node_Of (G, A);
         NB : constant Node := Node_Of (G, B);
      begin
         if not Matmul_Ok (NA.S, NB.S) then
            raise Shape_Error with "Matmul: inner dimensions differ";
         end if;
         declare
            S : constant Shape := Matmul_Shape (NA.S, NB.S);
            V : constant Params.Real_Access := Zeros (Numel (S));

            procedure Rows (Lo, Hi : Natural) is
               --  Each row's start once, not Offset (and its checked
               --  contract) per element: the inner loop is then plain
               --  arrays, which GCC vectorises. Same sums, same order.
               XA : Real_Array renames NA.Value.all;
               XB : Real_Array renames NB.Value.all;
               VV : Real_Array renames V.all;
               M  : constant Natural := NB.S.Cols;
            begin
               for I in Lo .. Hi loop
                  for K in 0 .. NA.S.Cols - 1 loop
                     declare
                        AIK : constant Real := XA (I * NA.S.Cols + K);
                        VI  : constant Natural := I * M;
                        BK  : constant Natural := K * M;
                     begin
                        for J in 0 .. M - 1 loop
                           VV (VI + J) := VV (VI + J) + AIK * XB (BK + J);
                        end loop;
                     end;
                  end loop;
               end loop;
            end Rows;
         begin
            Parallel.For_Each (0, NA.S.Rows - 1, Rows'Access,
                               Per_Item => Long_Long_Integer (NA.S.Cols) * Long_Long_Integer (NB.S.Cols));
            return Push (G, (Kind => Op_Matmul, A => A.Id, B => B.Id, S => S, Value => V, others => <>));
         end;
      end;
   end Matmul;

   function Transpose (G : in out Tape; A : Tensor) return Tensor is
   begin
      Check (G, A, "Transpose");
      declare
         NA : constant Node := Node_Of (G, A);
         S  : constant Shape := Transposed (NA.S);
         V  : constant Params.Real_Access := Zeros (Numel (S));
      begin
         for R in 0 .. NA.S.Rows - 1 loop
            for C in 0 .. NA.S.Cols - 1 loop
               --  Transposed: the element at (R, C) of A is at (C, R) of the result.
               V (Offset (S, R => C, C => R)) := NA.Value (Offset (NA.S, R, C));
            end loop;
         end loop;
         return Push (G, (Kind => Op_Transpose, A => A.Id, S => S, Value => V, others => <>));
      end;
   end Transpose;

   ------------------------------------------------------------ reductions

   function Reduce (G : in out Tape; K : Op; A : Tensor) return Tensor is
   begin
      Check (G, A, Op'Image (K));
      declare
         NA  : constant Node := Node_Of (G, A);
         V   : constant Params.Real_Access := Zeros (1);
         Acc : Real := 0.0;
      begin
         for X of NA.Value.all loop
            Acc := Acc + X;
         end loop;
         V (0) := (if K = Op_Mean then Acc / Real (Numel (NA.S)) else Acc);
         return Push (G, (Kind => K, A => A.Id, S => Scalar, Value => V, others => <>));
      end;
   end Reduce;

   function Sum (G : in out Tape; A : Tensor) return Tensor is (Reduce (G, Op_Sum, A));
   function Mean (G : in out Tape; A : Tensor) return Tensor is (Reduce (G, Op_Mean, A));

   --  Row R of X (shape S) as log-softmax, into Y; stable (subtract the max).
   procedure Row_Log_Softmax (S : Shape; X : Real_Array; Y : in out Real_Array; R : Natural) is
      Max : Real := X (Offset (S, R, 0));
      Sum : Real := 0.0;
   begin
      for C in 1 .. S.Cols - 1 loop
         Max := Real'Max (Max, X (Offset (S, R, C)));
      end loop;
      for C in 0 .. S.Cols - 1 loop
         Sum := Sum + Exp (X (Offset (S, R, C)) - Max);
      end loop;
      for C in 0 .. S.Cols - 1 loop
         Y (Offset (S, R, C)) := X (Offset (S, R, C)) - Max - Log (Sum);
      end loop;
   end Row_Log_Softmax;

   function Log_Softmax (G : in out Tape; A : Tensor) return Tensor is
   begin
      Check (G, A, "Log_Softmax");
      declare
         NA : constant Node := Node_Of (G, A);
         V  : constant Params.Real_Access := Zeros (Numel (NA.S));

         procedure Rows (Lo, Hi : Natural) is
         begin
            for R in Lo .. Hi loop
               Row_Log_Softmax (NA.S, NA.Value.all, V.all, R);
            end loop;
         end Rows;
      begin
         Parallel.For_Each (0, NA.S.Rows - 1, Rows'Access, Per_Item => 32 * Long_Long_Integer (NA.S.Cols));
         return Push (G, (Kind => Op_Log_Softmax, A => A.Id, S => NA.S, Value => V, others => <>));
      end;
   end Log_Softmax;

   function Cross_Entropy
     (G : in out Tape; Logits : Tensor; Targets : Index_Array) return Tensor is
   begin
      Check (G, Logits, "Cross_Entropy");
      declare
         NA   : constant Node := Node_Of (G, Logits);
         LS   : constant Params.Real_Access := Zeros (Numel (NA.S));
         V    : constant Params.Real_Access := Zeros (1);
         Ids  : Index_Access := new Index_Array (0 .. Targets'Length - 1);
         Loss : Real := 0.0;
      begin
         if Targets'Length /= NA.S.Rows then
            Free (Ids);
            raise Shape_Error with "Cross_Entropy: one target per row";
         end if;
         Ids.all := Targets;
         for R in 0 .. NA.S.Rows - 1 loop
            if Ids (R) >= NA.S.Cols then
               Free (Ids);
               raise Shape_Error with "Cross_Entropy: a target is not a column";
            end if;
         end loop;
         declare
            Row_Loss : Real_Array (0 .. NA.S.Rows - 1);

            --  Each row's log-softmax, its target's term, then its softmax,
            --  kept for Backward.
            procedure Rows (Lo, Hi : Natural) is
            begin
               for R in Lo .. Hi loop
                  Row_Log_Softmax (NA.S, NA.Value.all, LS.all, R);
                  Row_Loss (R) := LS (Offset (NA.S, R, Ids (R)));
                  for C in 0 .. NA.S.Cols - 1 loop
                     LS (Offset (NA.S, R, C)) := Exp (LS (Offset (NA.S, R, C)));
                  end loop;
               end loop;
            end Rows;
         begin
            Parallel.For_Each (0, NA.S.Rows - 1, Rows'Access, Per_Item => 48 * Long_Long_Integer (NA.S.Cols));
            --  Summed in row order, as one thread would.
            for R in Row_Loss'Range loop
               Loss := Loss - Row_Loss (R);
            end loop;
         end;
         V (0) := Loss / Real (NA.S.Rows);
         return Push (G, (Kind => Op_Cross_Entropy, A => Logits.Id, S => Scalar,
                          Value => V, Ids => Ids, Aux => LS, others => <>));
      end;
   end Cross_Entropy;

   function Embedding
     (G : in out Tape; St : Params.Store; P : Params.Param_Id; Ids : Index_Array)
      return Tensor
   is
      T : constant Shape := Params.Shape_Of (St, P);
   begin
      if Ids'Length = 0 or else Ids'Length > Max_Dim then
         raise Shape_Error with "Embedding: 1 to Max_Dim ids";
      end if;
      declare
         S     : constant Shape := (Rows => Ids'Length, Cols => T.Cols);
         Table : constant Real_Array := Params.Value (St, P);
         V     : Params.Real_Access;
         Kept  : Index_Access := new Index_Array (0 .. Ids'Length - 1);
      begin
         if not Valid (S) then
            Free (Kept);
            raise Shape_Error with "Embedding: too large";
         end if;
         Kept.all := Ids;
         V := Zeros (Numel (S));
         for R in 0 .. S.Rows - 1 loop
            if Kept (R) >= T.Rows then
               Free (Kept);
               Free (V);
               raise Shape_Error with "Embedding: an id is not a row";
            end if;
            for C in 0 .. S.Cols - 1 loop
               V (Offset (S, R, C)) := Table (Offset (T, Kept (R), C));
            end loop;
         end loop;
         return Push (G, (Kind => Op_Embedding, P => P, S => S, Value => V, Ids => Kept, others => <>));
      end;
   end Embedding;

   ------------------------------------------------- transformer pieces

   function Normalize (G : in out Tape; A : Tensor; Eps : Real := 1.0E-5) return Tensor is
   begin
      Check (G, A, "Normalize");
      declare
         NA  : constant Node := Node_Of (G, A);
         V   : constant Params.Real_Access := Zeros (Numel (NA.S));
         Inv : constant Params.Real_Access := Zeros (NA.S.Rows);
         N   : constant Real := Real (NA.S.Cols);

         procedure Rows (Lo, Hi : Natural) is
         begin
            for R in Lo .. Hi loop
               declare
                  Mean, Var : Real := 0.0;
               begin
                  for C in 0 .. NA.S.Cols - 1 loop
                     Mean := Mean + NA.Value (Offset (NA.S, R, C));
                  end loop;
                  Mean := Mean / N;
                  for C in 0 .. NA.S.Cols - 1 loop
                     Var := Var + (NA.Value (Offset (NA.S, R, C)) - Mean) ** 2;
                  end loop;
                  Inv (R) := 1.0 / Sqrt (Var / N + Eps);
                  for C in 0 .. NA.S.Cols - 1 loop
                     V (Offset (NA.S, R, C)) := (NA.Value (Offset (NA.S, R, C)) - Mean) * Inv (R);
                  end loop;
               end;
            end loop;
         end Rows;
      begin
         Parallel.For_Each (0, NA.S.Rows - 1, Rows'Access, Per_Item => 4 * Long_Long_Integer (NA.S.Cols));
         return Push (G, (Kind => Op_Normalize, A => A.Id, S => NA.S, Value => V, Aux => Inv, others => <>));
      end;
   end Normalize;

   function Mul_Row (G : in out Tape; A, Row : Tensor) return Tensor is
   begin
      Check (G, A, "Mul_Row");
      Check (G, Row, "Mul_Row");
      declare
         NA : constant Node := Node_Of (G, A);
         NR : constant Node := Node_Of (G, Row);
         V  : Params.Real_Access;
      begin
         if not Row_Ok (NA.S, NR.S) then
            raise Shape_Error with "Mul_Row: the row is not 1 x the columns";
         end if;
         V := Zeros (Numel (NA.S));
         for R in 0 .. NA.S.Rows - 1 loop
            for C in 0 .. NA.S.Cols - 1 loop
               V (Offset (NA.S, R, C)) := NA.Value (Offset (NA.S, R, C)) * NR.Value (C);
            end loop;
         end loop;
         return Push (G, (Kind => Op_Mul_Row, A => A.Id, B => Row.Id, S => NA.S, Value => V, others => <>));
      end;
   end Mul_Row;

   function Softmax (G : in out Tape; A : Tensor) return Tensor is
   begin
      Check (G, A, "Softmax");
      declare
         NA : constant Node := Node_Of (G, A);
         V  : constant Params.Real_Access := Zeros (Numel (NA.S));

         procedure Rows (Lo, Hi : Natural) is
         begin
            for R in Lo .. Hi loop
               Row_Log_Softmax (NA.S, NA.Value.all, V.all, R);
               for C in 0 .. NA.S.Cols - 1 loop
                  V (Offset (NA.S, R, C)) := Exp (V (Offset (NA.S, R, C)));
               end loop;
            end loop;
         end Rows;
      begin
         Parallel.For_Each (0, NA.S.Rows - 1, Rows'Access, Per_Item => 48 * Long_Long_Integer (NA.S.Cols));
         return Push (G, (Kind => Op_Softmax, A => A.Id, S => NA.S, Value => V, others => <>));
      end;
   end Softmax;

   function Slice_Cols (G : in out Tape; A : Tensor; From, Count : Natural) return Tensor is
   begin
      Check (G, A, "Slice_Cols");
      declare
         NA : constant Node := Node_Of (G, A);
      begin
         if Count = 0 or else From + Count > NA.S.Cols then
            raise Shape_Error with "Slice_Cols: the columns are not all A's";
         end if;
         declare
            S : constant Shape := (Rows => NA.S.Rows, Cols => Count);
            V : constant Params.Real_Access := Zeros (Numel (S));
         begin
            for R in 0 .. S.Rows - 1 loop
               for C in 0 .. Count - 1 loop
                  V (Offset (S, R, C)) := NA.Value (Offset (NA.S, R, From + C));
               end loop;
            end loop;
            return Push (G, (Kind => Op_Slice_Cols, A => A.Id, P => From, S => S, Value => V, others => <>));
         end;
      end;
   end Slice_Cols;

   function Slice_Rows (G : in out Tape; A : Tensor; From, Count : Natural) return Tensor is
   begin
      Check (G, A, "Slice_Rows");
      declare
         NA : constant Node := Node_Of (G, A);
      begin
         if Count = 0 or else From + Count > NA.S.Rows then
            raise Shape_Error with "Slice_Rows: the rows are not all A's";
         end if;
         declare
            S : constant Shape := (Rows => Count, Cols => NA.S.Cols);
            V : constant Params.Real_Access := Zeros (Numel (S));
         begin
            V.all := NA.Value (Offset (NA.S, From, 0) .. Offset (NA.S, From + Count - 1, NA.S.Cols - 1));
            return Push (G, (Kind => Op_Slice_Rows, A => A.Id, P => From, S => S, Value => V, others => <>));
         end;
      end;
   end Slice_Rows;

   function Concat_Cols (G : in out Tape; A, B : Tensor) return Tensor is
   begin
      Check (G, A, "Concat_Cols");
      Check (G, B, "Concat_Cols");
      declare
         NA : constant Node := Node_Of (G, A);
         NB : constant Node := Node_Of (G, B);
      begin
         if NA.S.Rows /= NB.S.Rows or else NA.S.Cols + NB.S.Cols > Max_Dim
           or else not Valid ((Rows => NA.S.Rows, Cols => NA.S.Cols + NB.S.Cols))
         then
            raise Shape_Error with "Concat_Cols: the rows differ";
         end if;
         declare
            S : constant Shape := (Rows => NA.S.Rows, Cols => NA.S.Cols + NB.S.Cols);
            V : constant Params.Real_Access := Zeros (Numel (S));
         begin
            for R in 0 .. S.Rows - 1 loop
               for C in 0 .. NA.S.Cols - 1 loop
                  V (Offset (S, R, C)) := NA.Value (Offset (NA.S, R, C));
               end loop;
               for C in 0 .. NB.S.Cols - 1 loop
                  V (Offset (S, R, NA.S.Cols + C)) := NB.Value (Offset (NB.S, R, C));
               end loop;
            end loop;
            return Push (G, (Kind => Op_Concat_Cols, A => A.Id, B => B.Id, S => S, Value => V, others => <>));
         end;
      end;
   end Concat_Cols;

   -------------------------------------------------------------- backward

   procedure Backward (G : in out Tape; Loss : Tensor; St : in out Params.Store) is
   begin
      Check (G, Loss, "Backward");
      if G.Nodes (Loss.Id).S /= Scalar then
         raise Shape_Error with "Backward: the loss is not 1 x 1";
      end if;
      for I in 1 .. G.Nodes.Last_Index loop
         if G.Nodes (I).Grad = null then
            G.Nodes (I).Grad := Zeros (Numel (G.Nodes (I).S));
         else
            G.Nodes (I).Grad.all := [others => 0.0];
         end if;
      end loop;
      G.Nodes (Loss.Id).Grad (0) := 1.0;

      for Id in reverse 1 .. Loss.Id loop
         if not G.Nodes (Id).Needs then
            goto Next;
         end if;
         declare
            N  : constant Node := G.Nodes (Id);
            D  : Real_Array renames N.Grad.all;
            Y  : Real_Array renames N.Value.all;
         begin
            case N.Kind is
               when Leaf =>
                  null;

               when Param_Leaf =>
                  declare
                     PG : Real_Array renames St.Items (N.P).Grad.all;
                  begin
                     for I in D'Range loop
                        PG (I) := PG (I) + D (I);
                     end loop;
                  end;

               when Op_Add | Op_Sub | Op_Mul =>
                  declare
                     DA : Real_Array renames G.Nodes (N.A).Grad.all;
                     DB : Real_Array renames G.Nodes (N.B).Grad.all;
                     XA : Real_Array renames G.Nodes (N.A).Value.all;
                     XB : Real_Array renames G.Nodes (N.B).Value.all;
                  begin
                     for I in D'Range loop
                        case N.Kind is
                           when Op_Add =>
                              DA (I) := DA (I) + D (I);
                              DB (I) := DB (I) + D (I);
                           when Op_Sub =>
                              DA (I) := DA (I) + D (I);
                              DB (I) := DB (I) - D (I);
                           when others =>
                              DA (I) := DA (I) + D (I) * XB (I);
                              DB (I) := DB (I) + D (I) * XA (I);
                        end case;
                     end loop;
                  end;

               when Op_Add_Row =>
                  declare
                     DA : Real_Array renames G.Nodes (N.A).Grad.all;
                     DR : Real_Array renames G.Nodes (N.B).Grad.all;
                  begin
                     for R in 0 .. N.S.Rows - 1 loop
                        for C in 0 .. N.S.Cols - 1 loop
                           DA (Offset (N.S, R, C)) := DA (Offset (N.S, R, C)) + D (Offset (N.S, R, C));
                           DR (C) := DR (C) + D (Offset (N.S, R, C));
                        end loop;
                     end loop;
                  end;

               when Op_Scale | Op_Relu | Op_Tanh | Op_Sigmoid | Op_Gelu =>
                  declare
                     DA : Real_Array renames G.Nodes (N.A).Grad.all;
                     XA : Real_Array renames G.Nodes (N.A).Value.all;
                     procedure Part (Lo, Hi : Natural) is
                     begin
                        for I in Lo .. Hi loop
                           DA (I) := DA (I) + D (I) *
                             (case N.Kind is
                                 when Op_Scale   => N.C,
                                 when Op_Relu    => (if XA (I) > 0.0 then 1.0 else 0.0),
                                 when Op_Tanh    => 1.0 - Y (I) * Y (I),
                                 when Op_Sigmoid => Y (I) * (1.0 - Y (I)),
                                 when others     =>
                                    (declare
                                        X : constant Real := XA (I);
                                        T : constant Real := Tanh (Sqrt_2_Over_Pi * (X + Gelu_K * X ** 3));
                                     begin
                                        0.5 * (1.0 + T)
                                        + 0.5 * X * (1.0 - T * T) * Sqrt_2_Over_Pi * (1.0 + 3.0 * Gelu_K * X * X)));
                        end loop;
                     end Part;
                  begin
                     Parallel.For_Each (D'First, D'Last, Part'Access,
                                        Per_Item => (if N.Kind in Op_Scale | Op_Relu then 1 else 32));
                  end;

               when Op_Matmul =>
                  declare
                     SA : constant Shape := G.Nodes (N.A).S;
                     SB : constant Shape := G.Nodes (N.B).S;
                     DA : Real_Array renames G.Nodes (N.A).Grad.all;
                     DB : Real_Array renames G.Nodes (N.B).Grad.all;
                     XA : Real_Array renames G.Nodes (N.A).Value.all;
                     XB : Real_Array renames G.Nodes (N.B).Value.all;
                     --  dA = dC Bt, by rows of A.
                     --  Each DA (I, K) adds its terms J = 0, 1, ... into a
                     --  sum that starts at zero, then the sum into DA: the
                     --  sums of a whole row I are kept side by side in Acc
                     --  and grown together, over B transposed (Bt), so the
                     --  inner loop runs over contiguous memory and GCC
                     --  vectorises it. Each sum still adds the same terms in
                     --  the same order, so the bits are those of a dot
                     --  product per element.
                     M  : constant Natural := SB.Cols;
                     KC : constant Natural := SA.Cols;
                     Bt : Params.Real_Access;

                     procedure A_Rows (Lo, Hi : Natural) is
                        Acc : Real_Array (0 .. KC - 1);
                        T   : Real_Array renames Bt.all;
                     begin
                        for I in Lo .. Hi loop
                           Acc := [others => 0.0];
                           for J in 0 .. M - 1 loop
                              declare
                                 DIJ : constant Real := D (I * M + J);
                                 TJ  : constant Natural := J * KC;
                              begin
                                 for K in 0 .. KC - 1 loop
                                    Acc (K) := Acc (K) + DIJ * T (TJ + K);
                                 end loop;
                              end;
                           end loop;
                           for K in 0 .. KC - 1 loop
                              DA (I * KC + K) := DA (I * KC + K) + Acc (K);
                           end loop;
                        end loop;
                     end A_Rows;

                     --  dB = At dC, by rows of B. Each element still adds
                     --  its terms in the order of A's rows.
                     procedure B_Rows (Lo, Hi : Natural) is
                        M : constant Natural := SB.Cols;
                     begin
                        for K in Lo .. Hi loop
                           for I in 0 .. SA.Rows - 1 loop
                              declare
                                 AIK : constant Real := XA (I * SA.Cols + K);
                                 BK  : constant Natural := K * M;
                                 DI  : constant Natural := I * M;
                              begin
                                 for J in 0 .. M - 1 loop
                                    DB (BK + J) := DB (BK + J) + AIK * D (DI + J);
                                 end loop;
                              end;
                           end loop;
                        end loop;
                     end B_Rows;

                     Work : constant Long_Long_Integer := Long_Long_Integer (SB.Cols);
                  begin
                     if G.Nodes (N.A).Needs then
                        Bt := Zeros (Numel (SB));
                        for K in 0 .. KC - 1 loop
                           for J in 0 .. M - 1 loop
                              Bt (J * KC + K) := XB (K * M + J);
                           end loop;
                        end loop;
                        Parallel.For_Each (0, SA.Rows - 1, A_Rows'Access,
                                           Per_Item => Work * Long_Long_Integer (SA.Cols));
                     end if;
                     Free (Bt);
                     if G.Nodes (N.B).Needs then
                        Parallel.For_Each (0, SB.Rows - 1, B_Rows'Access,
                                           Per_Item => Work * Long_Long_Integer (SA.Rows));
                     end if;
                  end;

               when Op_Transpose =>
                  declare
                     SA : constant Shape := G.Nodes (N.A).S;
                     DA : Real_Array renames G.Nodes (N.A).Grad.all;
                  begin
                     for R in 0 .. SA.Rows - 1 loop
                        for C in 0 .. SA.Cols - 1 loop
                           DA (Offset (SA, R, C)) := DA (Offset (SA, R, C)) + D (Offset (N.S, R => C, C => R));
                        end loop;
                     end loop;
                  end;

               when Op_Sum | Op_Mean =>
                  declare
                     DA : Real_Array renames G.Nodes (N.A).Grad.all;
                     K  : constant Real :=
                       (if N.Kind = Op_Mean then D (0) / Real (DA'Length) else D (0));
                  begin
                     for I in DA'Range loop
                        DA (I) := DA (I) + K;
                     end loop;
                  end;

               when Op_Log_Softmax =>
                  declare
                     DA : Real_Array renames G.Nodes (N.A).Grad.all;

                     procedure Rows (Lo, Hi : Natural) is
                     begin
                        for R in Lo .. Hi loop
                           declare
                              Total : Real := 0.0;
                           begin
                              for C in 0 .. N.S.Cols - 1 loop
                                 Total := Total + D (Offset (N.S, R, C));
                              end loop;
                              for C in 0 .. N.S.Cols - 1 loop
                                 DA (Offset (N.S, R, C)) := DA (Offset (N.S, R, C))
                                   + D (Offset (N.S, R, C)) - Exp (Y (Offset (N.S, R, C))) * Total;
                              end loop;
                           end;
                        end loop;
                     end Rows;
                  begin
                     Parallel.For_Each (0, N.S.Rows - 1, Rows'Access, Per_Item => 32 * Long_Long_Integer (N.S.Cols));
                  end;

               when Op_Cross_Entropy =>
                  declare
                     SA : constant Shape := G.Nodes (N.A).S;
                     DA : Real_Array renames G.Nodes (N.A).Grad.all;
                     K  : constant Real := D (0) / Real (SA.Rows);

                     procedure Rows (Lo, Hi : Natural) is
                     begin
                        for R in Lo .. Hi loop
                           for C in 0 .. SA.Cols - 1 loop
                              DA (Offset (SA, R, C)) := DA (Offset (SA, R, C)) + K *
                                (N.Aux (Offset (SA, R, C)) - (if C = N.Ids (R) then 1.0 else 0.0));
                           end loop;
                        end loop;
                     end Rows;
                  begin
                     Parallel.For_Each (0, SA.Rows - 1, Rows'Access, Per_Item => 4 * Long_Long_Integer (SA.Cols));
                  end;

               when Op_Normalize =>
                  --  dx = inv * (d - mean (d) - y * mean (d * y)), per row.
                  declare
                     DA : Real_Array renames G.Nodes (N.A).Grad.all;
                     Nc : constant Real := Real (N.S.Cols);

                     procedure Rows (Lo, Hi : Natural) is
                     begin
                        for R in Lo .. Hi loop
                           declare
                              Md, Mdy : Real := 0.0;
                           begin
                              for C in 0 .. N.S.Cols - 1 loop
                                 Md := Md + D (Offset (N.S, R, C));
                                 Mdy := Mdy + D (Offset (N.S, R, C)) * Y (Offset (N.S, R, C));
                              end loop;
                              Md := Md / Nc;
                              Mdy := Mdy / Nc;
                              for C in 0 .. N.S.Cols - 1 loop
                                 DA (Offset (N.S, R, C)) := DA (Offset (N.S, R, C))
                                   + N.Aux (R) * (D (Offset (N.S, R, C)) - Md - Y (Offset (N.S, R, C)) * Mdy);
                              end loop;
                           end;
                        end loop;
                     end Rows;
                  begin
                     Parallel.For_Each (0, N.S.Rows - 1, Rows'Access, Per_Item => 6 * Long_Long_Integer (N.S.Cols));
                  end;

               when Op_Mul_Row =>
                  declare
                     DA : Real_Array renames G.Nodes (N.A).Grad.all;
                     DR : Real_Array renames G.Nodes (N.B).Grad.all;
                     XA : Real_Array renames G.Nodes (N.A).Value.all;
                     XR : Real_Array renames G.Nodes (N.B).Value.all;
                  begin
                     for R in 0 .. N.S.Rows - 1 loop
                        for C in 0 .. N.S.Cols - 1 loop
                           DA (Offset (N.S, R, C)) := DA (Offset (N.S, R, C)) + D (Offset (N.S, R, C)) * XR (C);
                           DR (C) := DR (C) + D (Offset (N.S, R, C)) * XA (Offset (N.S, R, C));
                        end loop;
                     end loop;
                  end;

               when Op_Softmax =>
                  --  dx = y * (d - sum (d * y)), per row.
                  declare
                     DA : Real_Array renames G.Nodes (N.A).Grad.all;

                     procedure Rows (Lo, Hi : Natural) is
                     begin
                        for R in Lo .. Hi loop
                           declare
                              Dot : Real := 0.0;
                           begin
                              for C in 0 .. N.S.Cols - 1 loop
                                 Dot := Dot + D (Offset (N.S, R, C)) * Y (Offset (N.S, R, C));
                              end loop;
                              for C in 0 .. N.S.Cols - 1 loop
                                 DA (Offset (N.S, R, C)) := DA (Offset (N.S, R, C))
                                   + Y (Offset (N.S, R, C)) * (D (Offset (N.S, R, C)) - Dot);
                              end loop;
                           end;
                        end loop;
                     end Rows;
                  begin
                     Parallel.For_Each (0, N.S.Rows - 1, Rows'Access, Per_Item => 4 * Long_Long_Integer (N.S.Cols));
                  end;

               when Op_Slice_Cols =>
                  declare
                     SA : constant Shape := G.Nodes (N.A).S;
                     DA : Real_Array renames G.Nodes (N.A).Grad.all;
                  begin
                     for R in 0 .. N.S.Rows - 1 loop
                        for C in 0 .. N.S.Cols - 1 loop
                           DA (Offset (SA, R, N.P + C)) := DA (Offset (SA, R, N.P + C)) + D (Offset (N.S, R, C));
                        end loop;
                     end loop;
                  end;

               when Op_Slice_Rows =>
                  declare
                     SA    : constant Shape := G.Nodes (N.A).S;
                     DA    : Real_Array renames G.Nodes (N.A).Grad.all;
                     First : constant Natural := Offset (SA, N.P, 0);
                  begin
                     for I in D'Range loop
                        DA (First + I) := DA (First + I) + D (I);
                     end loop;
                  end;

               when Op_Concat_Cols =>
                  declare
                     SA : constant Shape := G.Nodes (N.A).S;
                     SB : constant Shape := G.Nodes (N.B).S;
                     DA : Real_Array renames G.Nodes (N.A).Grad.all;
                     DB : Real_Array renames G.Nodes (N.B).Grad.all;
                  begin
                     for R in 0 .. N.S.Rows - 1 loop
                        for C in 0 .. SA.Cols - 1 loop
                           DA (Offset (SA, R, C)) := DA (Offset (SA, R, C)) + D (Offset (N.S, R, C));
                        end loop;
                        for C in 0 .. SB.Cols - 1 loop
                           DB (Offset (SB, R, C)) := DB (Offset (SB, R, C)) + D (Offset (N.S, R, SA.Cols + C));
                        end loop;
                     end loop;
                  end;

               when Op_Embedding =>
                  declare
                     T  : constant Shape := St.Items (N.P).Shape;
                     PG : Real_Array renames St.Items (N.P).Grad.all;
                  begin
                     for R in 0 .. N.S.Rows - 1 loop
                        for C in 0 .. N.S.Cols - 1 loop
                           PG (Offset (T, N.Ids (R), C)) := PG (Offset (T, N.Ids (R), C)) + D (Offset (N.S, R, C));
                        end loop;
                     end loop;
                  end;
            end case;
         end;
         <<Next>>
      end loop;
   end Backward;

   procedure Clear (G : in out Tape) is
   begin
      for N of G.Nodes loop
         Free (N.Value);
         Free (N.Grad);
         Free (N.Aux);
         Free (N.Ids);
      end loop;
      G.Nodes.Clear;
   end Clear;

end Discere.Graph;
