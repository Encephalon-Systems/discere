--  Trainable parameters. A Store owns every parameter's value, its
--  accumulated gradient, and the optimiser's moments; a graph refers to a
--  parameter by its Param_Id, so the graph can be cleared each step while
--  the parameters persist.
with Ada.Containers.Vectors;
with Discere.Shapes; use Discere.Shapes;

package Discere.Params is

   type Real_Access is access Real_Array;

   type Param is record
      Shape : Discere.Shapes.Shape;
      Value : Real_Access;
      Grad  : Real_Access;
      M, V  : Real_Access;   --  AdamW's first and second moments
   end record;

   subtype Param_Id is Positive;

   package Param_Vectors is new Ada.Containers.Vectors (Param_Id, Param);

   type Store is record
      Items : Param_Vectors.Vector;
      Steps : Natural := 0;   --  optimiser steps taken (AdamW bias correction)
   end record;

   --  A new parameter of shape S holding Init (Init'Length = Numel (S)).
   function Add (St : in out Store; S : Shape; Init : Real_Array) return Param_Id
   with Pre => Valid (S) and then Init'Length = Numel (S);

   function Value (St : Store; P : Param_Id) return Real_Array;
   function Grad (St : Store; P : Param_Id) return Real_Array;
   function Shape_Of (St : Store; P : Param_Id) return Shape;

   procedure Set_Value (St : in out Store; P : Param_Id; X : Real_Array);

   --  Zero every gradient (before a new step's Backward).
   procedure Zero_Grad (St : in out Store);

   --  Total number of trainable values.
   function Count (St : Store) return Natural;

end Discere.Params;
