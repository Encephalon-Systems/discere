package body Discere.Params is

   function Add (St : in out Store; S : Shape; Init : Real_Array) return Param_Id is
      N : constant Positive := Numel (S);
      P : constant Param :=
        (Shape => S,
         Value => new Real_Array (0 .. N - 1),
         Grad  => new Real_Array'[0 .. N - 1 => 0.0],
         M     => new Real_Array'[0 .. N - 1 => 0.0],
         V     => new Real_Array'[0 .. N - 1 => 0.0]);
   begin
      --  Index from 0, whatever Init's bounds were (assignment slides).
      P.Value.all := Init;
      St.Items.Append (P);
      return St.Items.Last_Index;
   end Add;

   function Value (St : Store; P : Param_Id) return Real_Array is
     (St.Items (P).Value.all);

   function Grad (St : Store; P : Param_Id) return Real_Array is
     (St.Items (P).Grad.all);

   function Shape_Of (St : Store; P : Param_Id) return Shape is
     (St.Items (P).Shape);

   procedure Set_Value (St : in out Store; P : Param_Id; X : Real_Array) is
   begin
      St.Items (P).Value.all := X;
   end Set_Value;

   procedure Zero_Grad (St : in out Store) is
   begin
      for P of St.Items loop
         P.Grad.all := [others => 0.0];
      end loop;
   end Zero_Grad;

   function Count (St : Store) return Natural is
      N : Natural := 0;
   begin
      for P of St.Items loop
         N := N + P.Value'Length;
      end loop;
      return N;
   end Count;

end Discere.Params;
