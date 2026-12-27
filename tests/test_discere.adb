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
with Discere.Persist;
with Discere.Parallel;
with Ada.Real_Time;
with Ada.Directories;
with Ada.Streams.Stream_IO;
with Interfaces;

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
   function B_Normalize (G : in out Graph.Tape) return Tensor is (Weigh (G, Normalize (G, P (G, P1))));
   function B_Mul_Row (G : in out Graph.Tape) return Tensor is (Weigh (G, Mul_Row (G, P (G, P1), P (G, P4))));
   function B_Layer_Norm (G : in out Graph.Tape) return Tensor is
     (Weigh (G, Add_Row (G, Mul_Row (G, Normalize (G, Mul (G, P (G, P1), P (G, P2))), P (G, P4)), P (G, P4))));
   function B_Softmax (G : in out Graph.Tape) return Tensor is (Weigh (G, Softmax (G, P (G, P1))));
   function B_Slice_Cols (G : in out Graph.Tape) return Tensor is (Weigh (G, Slice_Cols (G, P (G, P1), 1, 2)));
   function B_Slice_Rows (G : in out Graph.Tape) return Tensor is (Weigh (G, Slice_Rows (G, P (G, P1), 1, 2)));
   function B_Concat_Cols (G : in out Graph.Tape) return Tensor is
     (Weigh (G, Concat_Cols (G, P (G, P1), Slice_Cols (G, P (G, P2), 0, 3))));
   --  One attention head, causal: softmax (Q Kt / 2 + mask) V.
   function B_Attention (G : in out Graph.Tape) return Tensor is
      Q    : constant Tensor := Slice_Cols (G, P (G, P1), 0, 2);
      K    : constant Tensor := Slice_Cols (G, P (G, P2), 0, 2);
      V    : constant Tensor := Slice_Cols (G, P (G, P2), 2, 2);
      Mask : constant Tensor :=
        Input (G, (Rows => 3, Cols => 3), [0.0, -1.0E9, -1.0E9, 0.0, 0.0, -1.0E9, 0.0, 0.0, 0.0]);
   begin
      return Weigh (G, Matmul (G, Softmax (G, Add (G, Scale (G, Matmul (G, Q, Transpose (G, K)), 0.5), Mask)), V));
   end B_Attention;
   --  Beside frozen weights (Input leaves): Backward computes no gradient
   --  for them, and the parameters' gradients must not change for it.
   function Fixed (Rows, Cols : Positive) return Real_Array is
     [for I in 0 .. Rows * Cols - 1 => 0.2 + 0.6 * Real ((I * 5) mod 7) / 7.0];
   function B_Frozen_Right (G : in out Graph.Tape) return Tensor is
     (Weigh (G, Matmul (G, P (G, P1), Input (G, (Rows => 4, Cols => 2), Fixed (4, 2)))));
   function B_Frozen_Left (G : in out Graph.Tape) return Tensor is
     (Weigh (G, Matmul (G, Input (G, (Rows => 2, Cols => 3), Fixed (2, 3)), P (G, P1))));
   function B_Frozen_Both (G : in out Graph.Tape) return Tensor is
     (Weigh (G, Add (G, Matmul (G, Input (G, (Rows => 3, Cols => 4), Fixed (3, 4)),
                                    Input (G, (Rows => 4, Cols => 4), Fixed (4, 4))),
                     P (G, P2))));
   --  An adapter on a frozen weight, as Aeterna learns: X W + (X A) B, with
   --  X = P1 (3x4), W frozen (4x4), A = P3 (4x2), B = two rows of P2 (2x4).
   function B_Frozen_Lora (G : in out Graph.Tape) return Tensor is
     (Weigh (G, Add (G, Matmul (G, P (G, P1), Input (G, (Rows => 4, Cols => 4), Fixed (4, 4))),
                     Matmul (G, Matmul (G, P (G, P1), P (G, P3)), Slice_Rows (G, P (G, P2), 1, 2)))));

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

   ----------------------------------------------------------- persistence

   --  Save, load into a freshly built model, and resume: the next step must
   --  give bit-identical values, because values, moments and the step count
   --  all came back. Then the refusals, and the three ways to keep saves.
   procedure Check_Persist is
      use Discere.Persist;
      Dir  : constant String := "obj/persist_test";
      Opt  : constant Discere.Optim.AdamW := (Learning_Rate => 0.05, Weight_Decay => 0.01, others => <>);
      X    : constant Real_Array := [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0];
      Y    : constant Discere.Graph.Index_Array := [0, 1, 1, 0];

      function Build (Seed : Positive) return Store is
         M   : Store;
         Gen : Discere.NN.Generator := (State => Interfaces.Unsigned_64 (Seed));
         L1  : constant Discere.NN.Linear := Discere.NN.New_Linear (M, Gen, 2, 8) with Unreferenced;
         L2  : constant Discere.NN.Linear := Discere.NN.New_Linear (M, Gen, 8, 2) with Unreferenced;
      begin
         return M;
      end Build;

      procedure Train (M : in out Store; Steps : Positive) is
         L1 : constant Discere.NN.Linear := (W => 1, B => 2);
         L2 : constant Discere.NN.Linear := (W => 3, B => 4);
      begin
         for I in 1 .. Steps loop
            declare
               G    : Tape;
               H    : constant Tensor := Tanh (G, Discere.NN.Forward (L1, G, M, Input (G, (4, 2), X)));
               Loss : constant Tensor := Cross_Entropy (G, Discere.NN.Forward (L2, G, M, H), Y);
            begin
               Zero_Grad (M);
               Backward (G, Loss, M);
               Discere.Optim.Step (Opt, M);
               Clear (G);
            end;
         end loop;
      end Train;

      function Same (A, B : Store) return Boolean is
      begin
         if A.Steps /= B.Steps or else A.Items.Last_Index /= B.Items.Last_Index then
            return False;
         end if;
         for I in A.Items.First_Index .. A.Items.Last_Index loop
            if A.Items (I).Shape /= B.Items (I).Shape
              or else A.Items (I).Value.all /= B.Items (I).Value.all
              or else A.Items (I).M.all /= B.Items (I).M.all
              or else A.Items (I).V.all /= B.Items (I).V.all
            then
               return False;
            end if;
         end loop;
         return True;
      end Same;

      Trained : Store := Build (7);
      Fresh   : Store := Build (99);
   begin
      if Ada.Directories.Exists (Dir) then
         Ada.Directories.Delete_Tree (Dir);
      end if;
      Ada.Directories.Create_Path (Dir);
      Train (Trained, 40);
      Save (Trained, Dir & "/m.dsc");
      Expect (not Same (Trained, Fresh), "persist: a fresh model differs before loading");
      Load (Fresh, Dir & "/m.dsc");
      Expect (Same (Trained, Fresh), "persist: values, moments and step count restored exactly");
      Train (Trained, 5);
      Train (Fresh, 5);
      Expect (Same (Trained, Fresh), "persist: training resumes bit for bit");

      --  Refusals leave the store as it was.
      declare
         Other : Store;
         Gen   : Discere.NN.Generator := (State => 3);
         L     : constant Discere.NN.Linear := Discere.NN.New_Linear (Other, Gen, 2, 9) with Unreferenced;
         L2    : constant Discere.NN.Linear := Discere.NN.New_Linear (Other, Gen, 9, 2) with Unreferenced;
         Copy  : constant Real_Array := Other.Items (1).Value.all;
         Raised : Boolean := False;
      begin
         begin
            Load (Other, Dir & "/m.dsc");
         exception
            when Format_Error => Raised := True;
         end;
         Expect (Raised and then Other.Items (1).Value.all = Copy,
                 "persist: another shape is refused, the store unchanged");
      end;
      declare
         F      : Ada.Streams.Stream_IO.File_Type;
         Raised : Boolean := False;
      begin
         Ada.Streams.Stream_IO.Create (F, Ada.Streams.Stream_IO.Out_File, Dir & "/short.dsc");
         String'Write (Ada.Streams.Stream_IO.Stream (F), "DISCERE1" & Character'Val (1));
         Ada.Streams.Stream_IO.Close (F);
         begin
            Load (Fresh, Dir & "/short.dsc");
         exception
            when Format_Error => Raised := True;
         end;
         Expect (Raised, "persist: a truncated file is refused");
         Raised := False;
         begin
            Load (Fresh, "discere.gpr");
         exception
            when Format_Error => Raised := True;
         end;
         Expect (Raised, "persist: a file that is not Discere's is refused");
      end;

      --  The three ways to keep saves.
      declare
         use Ada.Directories;
         Base : constant String := Dir & "/run";
         S    : Saver := Open (Base, Overwrite);
      begin
         Save (S, Trained);
         Save (S, Trained);
         Expect (Last_Written (S) = Base & ".dsc" and then Exists (Base & ".dsc")
                 and then not Exists (Base & "-0001.dsc"),
                 "persist: Overwrite keeps one file");
         S := Open (Base, Per_Session);
         Save (S, Trained);
         Save (S, Trained);
         Expect (Last_Written (S) = Base & "-0001.dsc" and then not Exists (Base & "-0002.dsc"),
                 "persist: Per_Session rewrites its own file");
         S := Open (Base, Per_Session);
         Save (S, Trained);
         Expect (Last_Written (S) = Base & "-0002.dsc", "persist: the next session gets the next file");
         S := Open (Base, Per_Save);
         Save (S, Trained);
         Save (S, Trained);
         Expect (Last_Written (S) = Base & "-0004.dsc" and then Exists (Base & "-0003.dsc"),
                 "persist: Per_Save keeps every save");
         Expect (Latest (Base) = Base & "-0004.dsc" and then Latest (Dir & "/none") = "",
                 "persist: Latest finds the newest save");
         Load (Fresh, Latest (Base));
         Expect (Same (Trained, Fresh), "persist: the newest save loads");
         Expect (not Exists (Base & "-0004.dsc.tmp"), "persist: no temporary file is left");
      end;
      Ada.Directories.Delete_Tree (Dir);
   end Check_Persist;

   ------------------------------------------------------------- threads

   --  Half the physical cores, at least one; every index covered once; an
   --  exception in a worker reaches the caller; and one step of a model large
   --  enough to be split gives the same bits on one thread and on many.
   procedure Check_Threads is
      use Ada.Real_Time;
      Default : constant Positive := Discere.Parallel.Threads;
      Many    : constant Positive := Positive'Max (Default, 4);
   begin
      Put_Line ("     " & Positive'Image (Discere.Parallel.Physical_Cores) & " physical cores,"
                & Positive'Image (Default) & " threads");
      Expect (Default = Positive'Max (Discere.Parallel.Physical_Cores / 2, 1),
              "threads: half the physical cores, at least 1");

      Discere.Parallel.Set_Threads (Many);
      declare
         Marks : array (0 .. 9_999) of Natural := [others => 0];
         procedure Mark (Lo, Hi : Natural) is
         begin
            for I in Lo .. Hi loop
               Marks (I) := Marks (I) + 1;
            end loop;
         end Mark;
      begin
         Discere.Parallel.For_Each (0, Marks'Last, Mark'Access, Per_Item => 1_000);
         Expect ((for all M of Marks => M = 1), "threads: every index once");
      end;
      declare
         procedure Fail (Lo, Hi : Natural) is
         begin
            if Lo > 0 and then Hi >= Lo then
               raise Program_Error with "part from" & Natural'Image (Lo);
            end if;
         end Fail;
         Raised : Boolean := False;
      begin
         begin
            Discere.Parallel.For_Each (0, 999, Fail'Access, Per_Item => 1_000);
         exception
            when Program_Error =>
               Raised := True;
         end;
         Expect (Raised, "threads: a worker's exception reaches the caller");
      end;

      declare
         Model : Store;
         Init  : Discere.NN.Generator;
         W1    : constant Param_Id := Add (Model, (Rows => 96, Cols => 160), [0 .. 96 * 160 - 1 => 0.0]);
         W2    : constant Param_Id := Add (Model, (Rows => 160, Cols => 300), [0 .. 160 * 300 - 1 => 0.0]);
         X     : Real_Array (0 .. 64 * 96 - 1);
         Y     : Index_Array (0 .. 63);

         type Result is record
            Loss   : Real;
            G1, G2 : Real_Array (0 .. 160 * 300 - 1);
         end record;

         procedure Step (R : out Result; Took : out Duration) is
            G     : Tape;
            Start : constant Time := Clock;
         begin
            Zero_Grad (Model);
            declare
               H : constant Tensor := Gelu (G, Matmul (G, Input (G, (64, 96), X), Var (G, Model, W1)));
               L : constant Tensor := Cross_Entropy (G, Matmul (G, H, Var (G, Model, W2)), Y);
            begin
               Backward (G, L, Model);
               R.Loss := Item (G, L);
            end;
            Took := To_Duration (Clock - Start);
            R.G1 := [others => 0.0];
            R.G1 (0 .. 96 * 160 - 1) := Params.Grad (Model, W1);
            R.G2 := Params.Grad (Model, W2);
            Clear (G);
         end Step;

         One, Several : Result;
         T1, Tn       : Duration;
      begin
         for V of X loop
            V := Discere.NN.Uniform (Init, 1.0);
         end loop;
         for I in Y'Range loop
            Y (I) := (I * 37) mod 300;
         end loop;
         Params.Set_Value (Model, W1, [for I in 0 .. 96 * 160 - 1 => Discere.NN.Uniform (Init, 0.1)]);
         Params.Set_Value (Model, W2, [for I in 0 .. 160 * 300 - 1 => Discere.NN.Uniform (Init, 0.1)]);
         Discere.Parallel.Set_Threads (1);
         Step (One, T1);
         Discere.Parallel.Set_Threads (Many);
         Step (Several, Tn);
         Put_Line ("      one step: 1 thread" & Duration'Image (T1) & " s," & Positive'Image (Many)
                   & " threads" & Duration'Image (Tn) & " s");
         Expect (One.Loss = Several.Loss and then One.G1 = Several.G1 and then One.G2 = Several.G2,
                 "threads: one and many give the same bits");
      end;
      Discere.Parallel.Set_Threads (Default);
   end Check_Threads;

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
   Check_Grad ("Normalize", B_Normalize'Access);
   Check_Grad ("Mul_Row", B_Mul_Row'Access);
   Check_Grad ("a layer norm", B_Layer_Norm'Access);
   Check_Grad ("Softmax", B_Softmax'Access);
   Check_Grad ("Slice_Cols", B_Slice_Cols'Access);
   Check_Grad ("Slice_Rows", B_Slice_Rows'Access);
   Check_Grad ("Concat_Cols", B_Concat_Cols'Access);
   Check_Grad ("causal attention", B_Attention'Access);
   Check_Grad ("a small MLP", B_Mlp'Access);
   Check_Grad ("Matmul by a frozen weight", B_Frozen_Right'Access);
   Check_Grad ("Matmul of a frozen weight", B_Frozen_Left'Access);
   Check_Grad ("a frozen product beside a parameter", B_Frozen_Both'Access);
   Check_Grad ("an adapter on a frozen weight", B_Frozen_Lora'Access);
   declare
      G : Graph.Tape;
      W : constant Tensor := Input (G, (Rows => 4, Cols => 2), Fixed (4, 2));
      L : constant Tensor := Weigh (G, Matmul (G, P (G, P1), W));
   begin
      Zero_Grad (St);
      Backward (G, L, St);
      Expect ((for all V of Grad (G, W) => V = 0.0) and then (for some V of Grad (St, P1) => V /= 0.0),
              "a frozen weight gets no gradient; the parameter beside it does");
      Clear (G);
   end;
   Check_Shape_Errors;
   Check_Xor;
   Check_Next_Token;
   Check_Persist;
   Check_Threads;

   New_Line;
   Put_Line (if Failures = 0 then "all passed" else Natural'Image (Failures) & " failed");
   Ada.Command_Line.Set_Exit_Status (if Failures = 0 then 0 else 1);
end Test_Discere;
