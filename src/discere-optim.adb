with Ada.Numerics.Elementary_Functions; use Ada.Numerics.Elementary_Functions;

package body Discere.Optim is

   procedure SGD_Step (St : in out Store; Learning_Rate : Real) is
   begin
      for P of St.Items loop
         for I in P.Value'Range loop
            P.Value (I) := P.Value (I) - Learning_Rate * P.Grad (I);
         end loop;
      end loop;
      St.Steps := St.Steps + 1;
   end SGD_Step;

   procedure Step (Opt : AdamW; St : in out Store) is
      T  : constant Natural := St.Steps + 1;
      C1 : constant Real := 1.0 - Opt.Beta_1 ** T;
      C2 : constant Real := 1.0 - Opt.Beta_2 ** T;
   begin
      for P of St.Items loop
         for I in P.Value'Range loop
            declare
               G : constant Real := P.Grad (I);
            begin
               P.M (I) := Opt.Beta_1 * P.M (I) + (1.0 - Opt.Beta_1) * G;
               P.V (I) := Opt.Beta_2 * P.V (I) + (1.0 - Opt.Beta_2) * G * G;
               P.Value (I) := P.Value (I) * (1.0 - Opt.Learning_Rate * Opt.Weight_Decay)
                 - Opt.Learning_Rate * (P.M (I) / C1) / (Sqrt (P.V (I) / C2) + Opt.Epsilon);
            end;
         end loop;
      end loop;
      St.Steps := T;
   end Step;

end Discere.Optim;
