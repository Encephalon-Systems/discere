--  Discere's tests. Every op's gradient against central finite differences;
--  shape errors; and two models that must learn: XOR (needs the hidden
--  layer) and a next-token table (embedding, linear, cross-entropy: the
--  pieces of a language model). Exit status 1 on any failure.
with Ada.Text_IO; use Ada.Text_IO;
with Ada.Command_Line;
with Discere;        use Discere;
with Discere.Shapes; use Discere.Shapes;
with Discere.Params; use Discere.Params;
with Discere.Graph;  use Discere.Graph;
with Discere.NN;
with Discere.Optim;

procedure Test_Discere is

   Failures : Natural := 0;

   procedure Expect (Ok : Boolean; What : String) is
   begin
      if Ok then
         Put_Line ("ok   " & What);
      else
         Put_Line ("FAIL " & What);
         Failures := Failures + 1;
      end if;
   end Expect;

   --------------------------------------------------- gradient checking

   --  Fixed parameters: P1, P2 3x4; P3 4x2; P4 1x4; P5 5x4 (a table).
   St  : Store;
   Gen : Discere.NN.Generator;
   P1, P2, P3, P4, P5 : Param_Id;

   --  Values kept 0.1 or more from 0, so relu is differentiable within eps.
   function Away (N : Positive) return Real_Array is
      X : Real_Array (0 .. N - 1);
   begin
      for V of X loop
         declare
            U : constant Real := Discere.NN.Uniform (Gen, 1.0);
         begin
            V := (if U < 0.0 then -0.1 + 0.9 * U else 0.1 + 0.9 * U);
         end;
      end loop;
      return X;
   end Away;

   --  A fixed weighting, so a loss Sum (Result * R) has a different gradient
   --  in every element.
   function Weigh (G : in out Graph.Tape; Result : Tensor) return Tensor is
      S : constant Shape := Shape_Of (G, Result);
      R : Real_Array (0 .. Numel (S) - 1);
   begin
      for I in R'Range loop
         R (I) := 0.3 + 0.7 * Real ((I * 7) mod 11) / 11.0;
      end loop;
      return Sum (G, Mul (G, Result, Input (G, S, R)));
   end Weigh;

   type Param_Id_List is array (Positive range <>) of Param_Id;

   type Builder is access function (G : in out Graph.Tape) return Tensor;

   function P (G : in out Graph.Tape; Id : Param_Id) return Tensor is (Var (G, St, Id));

   function B_Add (G : in out Graph.Tape) return Tensor is (Weigh (G, Add (G, P (G, P1), P (G, P2))));
   function B_Sub (G : in out Graph.Tape) return Tensor is (Weigh (G, Sub (G, P (G, P1), P (G, P2))));
   function B_Mul (G : in out Graph.Tape) return Tensor is (Weigh (G, Mul (G, P (G, P1), P (G, P2))));
   function B_Add_Row (G : in out Graph.Tape) return Tensor is (Weigh (G, Add_Row (G, P (G, P1), P (G, P4))));
   function B_Scale (G : in out Graph.Tape) return Tensor is (Weigh (G, Scale (G, P (G, P1), -1.5)));
   function B_Matmul (G : in out Graph.Tape) return Tensor is (Weigh (G, Matmul (G, P (G, P1), P (G, P3))));
   function B_Transpose (G : in out Graph.Tape) return Tensor is (Weigh (G, Transpose (G, P (G, P1))));
   function B_Relu (G : in out Graph.Tape) return Tensor is (Weigh (G, Relu (G, P (G, P1))));
   function B_Tanh (G : in out Graph.Tape) return Tensor is (Weigh (G, Tanh (G, P (G, P1))));
   function B_Sigmoid (G : in out Graph.Tape) return Tensor is (Weigh (G, Sigmoid (G, P (G, P1))));
   function B_Gelu (G : in out Graph.Tape) return Tensor is (Weigh (G, Gelu (G, P (G, P1))));
   function B_Sum (G : in out Graph.Tape) return Tensor is (Sum (G, Mul (G, P (G, P1), P (G, P2))));
   function B_Mean (G : in out Graph.Tape) return Tensor is (Mean (G, Mul (G, P (G, P1), P (G, P2))));
   function B_Log_Softmax (G : in out Graph.Tape) return Tensor is (Weigh (G, Log_Softmax (G, P (G, P1))));
   function B_Cross_Entropy (G : in out Graph.Tape) return Tensor is
     (Cross_Entropy (G, Matmul (G, P (G, P1), P (G, P3)), [0, 1, 1]));
   function B_Embedding (G : in out Graph.Tape) return Tensor is
     (Weigh (G, Embedding (G, St, P5, [3, 0, 3])));
   function B_Mlp (G : in out Graph.Tape) return Tensor is
     (Cross_Entropy
        (G, Matmul (G, Tanh (G, Add_Row (G, Mul (G, P (G, P1), P (G, P2)), P (G, P4))), P (G, P3)),
         [1, 0, 1]));

   function Loss_Of (B : Builder) return Real is
      G : Graph.Tape;
      L : Tensor;
      V : Real;
   begin
      L := B (G);
      V := Item (G, L);
      Clear (G);
      return V;
   end Loss_Of;

   procedure Check_Grad (Name : String; B : Builder) is
      Eps   : constant Real := 1.0E-2;
      G     : Graph.Tape;
      Worst : Real := 0.0;
   begin
      Zero_Grad (St);
      declare
         L : constant Tensor := B (G);
      begin
         Backward (G, L, St);
      end;
      Clear (G);
      for Id of Param_Id_List'[P1, P2, P3, P4, P5] loop
         declare
            X0 : constant Real_Array := Value (St, Id);
            An : constant Real_Array := Grad (St, Id);
            X  : Real_Array := X0;
         begin
            for I in X0'Range loop
               X (I) := X0 (I) + Eps;
               Set_Value (St, Id, X);
               declare
                  Up : constant Real := Loss_Of (B);
               begin
                  X (I) := X0 (I) - Eps;
                  Set_Value (St, Id, X);
                  declare
                     Num : constant Real := (Up - Loss_Of (B)) / (2.0 * Eps);
                     Err : constant Real :=
                       abs (Num - An (I)) / Real'Max (1.0, Real'Max (abs Num, abs An (I)));
                  begin
                     Worst := Real'Max (Worst, Err);
                  end;
               end;
               X (I) := X0 (I);
               Set_Value (St, Id, X);
            end loop;
         end;
      end loop;
      Expect (Worst < 2.0E-3, "gradient of " & Name & " (worst error" & Real'Image (Worst) & ")");
   end Check_Grad;

   ---------------------------------------------------------- shape errors

   procedure Check_Shape_Errors is
      G      : Graph.Tape;
      Raised : Boolean := False;
   begin
      begin
         declare
            T : constant Tensor := Matmul (G, P (G, P1), P (G, P2));   --  3x4 by 3x4
         begin
            pragma Unreferenced (T);
         end;
      exception
         when Shape_Error => Raised := True;
      end;
      Expect (Raised, "Matmul of 3x4 by 3x4 raises Shape_Error");
      Raised := False;
      begin
         declare
            T : constant Tensor := Cross_Entropy (G, P (G, P1), [0, 4, 1]);   --  column 4 of 4
         begin
            pragma Unreferenced (T);
         end;
      exception
         when Shape_Error => Raised := True;
      end;
      Expect (Raised, "Cross_Entropy with a target past the last column raises Shape_Error");
      Clear (G);
   end Check_Shape_Errors;

   ---------------------------------------------------------- learning

   procedure Check_Xor is
      Model : Store;
      Init  : Discere.NN.Generator;
      L1    : constant Discere.NN.Linear := Discere.NN.New_Linear (Model, Init, 2, 8);
      L2    : constant Discere.NN.Linear := Discere.NN.New_Linear (Model, Init, 8, 2);
      Opt   : constant Discere.Optim.AdamW :=
        (Learning_Rate => 0.05, Weight_Decay => 0.0, others => <>);
      X     : constant Real_Array := [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0];
      Y     : constant Index_Array := [0, 1, 1, 0];
      Last  : Real := 0.0;
      Right : Natural := 0;
   begin
      for Step in 1 .. 300 loop
         declare
            G      : Graph.Tape;
            Input_T : constant Tensor := Input (G, (Rows => 4, Cols => 2), X);
            Hidden : constant Tensor := Tanh (G, Discere.NN.Forward (L1, G, Model, Input_T));
            Logits : constant Tensor := Discere.NN.Forward (L2, G, Model, Hidden);
            Loss   : constant Tensor := Cross_Entropy (G, Logits, Y);
         begin
            Zero_Grad (Model);
            Backward (G, Loss, Model);
            Discere.Optim.Step (Opt, Model);
            Last := Item (G, Loss);
            if Step = 300 then
               declare
                  V : constant Real_Array := Value (G, Logits);
               begin
                  for R in 0 .. 3 loop
                     if (if V (2 * R + 1) > V (2 * R) then 1 else 0) = Y (R) then
                        Right := Right + 1;
                     end if;
                  end loop;
               end;
            end if;
            Clear (G);
         end;
      end loop;
      Expect (Last < 0.05 and then Right = 4,
              "XOR learned: 4/4 right, loss" & Real'Image (Last) & " after 300 AdamW steps");
   end Check_Xor;

   --  Next token: token i is followed by (i * 3 + 1) mod 7.
   procedure Check_Next_Token is
      Model : Store;
      Init  : Discere.NN.Generator := (State => 7);
      E     : constant Discere.NN.Embedding := Discere.NN.New_Embedding (Model, Init, 7, 16);
      Out_L : constant Discere.NN.Linear := Discere.NN.New_Linear (Model, Init, 16, 7);
      Opt   : constant Discere.Optim.AdamW := (Learning_Rate => 0.02, others => <>);
      Ids   : constant Index_Array := [0, 1, 2, 3, 4, 5, 6];
      Next  : Index_Array (0 .. 6);
      First, Last : Real := 0.0;
   begin
      for I in Next'Range loop
         Next (I) := (I * 3 + 1) mod 7;
      end loop;
      for Step in 1 .. 200 loop
         declare
            G      : Graph.Tape;
            Logits : constant Tensor :=
              Discere.NN.Forward (Out_L, G, Model, Gelu (G, Discere.NN.Forward (E, G, Model, Ids)));
            Loss   : constant Tensor := Cross_Entropy (G, Logits, Next);
         begin
            Zero_Grad (Model);
            Backward (G, Loss, Model);
            Discere.Optim.Step (Opt, Model);
            if Step = 1 then
               First := Item (G, Loss);
            end if;
            Last := Item (G, Loss);
            Clear (G);
         end;
      end loop;
      Expect (First > 1.0 and then Last < 0.05,
              "next-token table learned: loss" & Real'Image (First) & " ->" & Real'Image (Last));
   end Check_Next_Token;

begin
   P1 := Add (St, (Rows => 3, Cols => 4), Away (12));
   P2 := Add (St, (Rows => 3, Cols => 4), Away (12));
   P3 := Add (St, (Rows => 4, Cols => 2), Away (8));
   P4 := Add (St, (Rows => 1, Cols => 4), Away (4));
   P5 := Add (St, (Rows => 5, Cols => 4), Away (20));

   Check_Grad ("Add", B_Add'Access);
   Check_Grad ("Sub", B_Sub'Access);
   Check_Grad ("Mul", B_Mul'Access);
   Check_Grad ("Add_Row", B_Add_Row'Access);
   Check_Grad ("Scale", B_Scale'Access);
   Check_Grad ("Matmul", B_Matmul'Access);
   Check_Grad ("Transpose", B_Transpose'Access);
   Check_Grad ("Relu", B_Relu'Access);
   Check_Grad ("Tanh", B_Tanh'Access);
   Check_Grad ("Sigmoid", B_Sigmoid'Access);
   Check_Grad ("Gelu", B_Gelu'Access);
   Check_Grad ("Sum", B_Sum'Access);
   Check_Grad ("Mean", B_Mean'Access);
   Check_Grad ("Log_Softmax", B_Log_Softmax'Access);
   Check_Grad ("Cross_Entropy", B_Cross_Entropy'Access);
   Check_Grad ("Embedding", B_Embedding'Access);
   Check_Grad ("a small MLP", B_Mlp'Access);
   Check_Shape_Errors;
   Check_Xor;
   Check_Next_Token;

   New_Line;
   Put_Line (if Failures = 0 then "all passed" else Natural'Image (Failures) & " failed");
   Ada.Command_Line.Set_Exit_Status (if Failures = 0 then 0 else 1);
end Test_Discere;
