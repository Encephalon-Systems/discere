with Ada.Directories;
with Ada.IO_Exceptions;
with Ada.Unchecked_Deallocation;
with Ada.Streams;           use Ada.Streams;
with Ada.Streams.Stream_IO;
with Ada.Unchecked_Conversion;
with GNAT.OS_Lib;
with Interfaces;            use Interfaces;
with Discere.Shapes;        use Discere.Shapes;

package body Discere.Persist is

   Magic   : constant String := "DISCERE1";
   Version : constant := 1;
   Ext     : constant String := ".dsc";

   function Bits is new Ada.Unchecked_Conversion (Real, Unsigned_32);
   function From_Bits is new Ada.Unchecked_Conversion (Unsigned_32, Real);

   --------------------------------------------------------------- writing

   type Buffer is access Stream_Element_Array;

   procedure Free_Buffer (B : in out Buffer);

   procedure Put_U32 (B : Buffer; At_I : in out Stream_Element_Offset; V : Unsigned_32) is
   begin
      for K in 0 .. 3 loop
         B (At_I) := Stream_Element (Shift_Right (V, 8 * K) and 16#FF#);
         At_I := At_I + 1;
      end loop;
   end Put_U32;

   procedure Put_U64 (B : Buffer; At_I : in out Stream_Element_Offset; V : Unsigned_64) is
   begin
      Put_U32 (B, At_I, Unsigned_32 (V and 16#FFFF_FFFF#));
      Put_U32 (B, At_I, Unsigned_32 (Shift_Right (V, 32)));
   end Put_U64;

   procedure Put_Reals (B : Buffer; At_I : in out Stream_Element_Offset; X : Real_Array) is
   begin
      for V of X loop
         Put_U32 (B, At_I, Bits (V));
      end loop;
   end Put_Reals;

   function Size_Of (St : Store) return Stream_Element_Offset is
      N : Stream_Element_Offset := Magic'Length + 4 + 8 + 4;
   begin
      for P of St.Items loop
         N := N + 8 + 3 * 4 * Stream_Element_Offset (P.Value'Length);
      end loop;
      return N;
   end Size_Of;

   procedure Save (St : Store; Path : String) is
      use Ada.Streams.Stream_IO;
      B    : Buffer := new Stream_Element_Array (1 .. Size_Of (St));
      At_I : Stream_Element_Offset := 1;
      Tmp  : constant String := Path & ".tmp";
      F    : File_Type;
      Ok   : Boolean;
   begin
      for C of Magic loop
         B (At_I) := Stream_Element (Character'Pos (C));
         At_I := At_I + 1;
      end loop;
      Put_U32 (B, At_I, Version);
      Put_U64 (B, At_I, Unsigned_64 (St.Steps));
      Put_U32 (B, At_I, Unsigned_32 (St.Items.Length));
      for P of St.Items loop
         Put_U32 (B, At_I, Unsigned_32 (P.Shape.Rows));
         Put_U32 (B, At_I, Unsigned_32 (P.Shape.Cols));
         Put_Reals (B, At_I, P.Value.all);
         Put_Reals (B, At_I, P.M.all);
         Put_Reals (B, At_I, P.V.all);
      end loop;
      pragma Assert (At_I = B'Last + 1);
      Create (F, Out_File, Tmp);
      Write (F, B.all);
      Close (F);
      Free_Buffer (B);
      --  rename(2): replaces Path in one step, so it is never half-written.
      GNAT.OS_Lib.Rename_File (Tmp, Path, Ok);
      if not Ok then
         raise Ada.IO_Exceptions.Use_Error with "cannot move " & Tmp & " to " & Path;
      end if;
   end Save;

   --------------------------------------------------------------- reading

   procedure Load (St : in out Store; Path : String) is
      use Ada.Streams.Stream_IO;
      F    : File_Type;
      B    : Buffer;
      At_I : Stream_Element_Offset := 1;

      function Need (N : Stream_Element_Offset) return Boolean is (At_I + N - 1 <= B'Last);

      function U32 return Unsigned_32 is
         V : Unsigned_32 := 0;
      begin
         if not Need (4) then
            raise Format_Error with Path & ": truncated";
         end if;
         for K in 0 .. 3 loop
            V := V or Shift_Left (Unsigned_32 (B (At_I)), 8 * K);
            At_I := At_I + 1;
         end loop;
         return V;
      end U32;

      procedure Fill (X : Real_Access) is
      begin
         for V of X.all loop
            V := From_Bits (U32);
         end loop;
      end Fill;

      Steps : Unsigned_64;
   begin
      Open (F, In_File, Path);
      B := new Stream_Element_Array (1 .. Stream_Element_Offset (Size (F)));
      if B'Length > 0 then
         Read (F, B.all, At_I);
      end if;
      Close (F);
      At_I := 1;
      if B'Length < Magic'Length then
         raise Format_Error with Path & ": not a Discere file";
      end if;
      for C of Magic loop
         if B (At_I) /= Stream_Element (Character'Pos (C)) then
            raise Format_Error with Path & ": not a Discere file";
         end if;
         At_I := At_I + 1;
      end loop;
      if U32 /= Version then
         raise Format_Error with Path & ": unsupported version";
      end if;
      Steps := Unsigned_64 (U32);
      Steps := Steps or Shift_Left (Unsigned_64 (U32), 32);
      if Steps > Unsigned_64 (Natural'Last) then
         raise Format_Error with Path & ": step count out of range";
      end if;
      if U32 /= Unsigned_32 (St.Items.Length) then
         raise Format_Error with Path & ": holds a different number of parameters";
      end if;
      --  Check every shape and the length before changing anything.
      declare
         Start : constant Stream_Element_Offset := At_I;
      begin
         for I in St.Items.First_Index .. St.Items.Last_Index loop
            declare
               S    : constant Shape := St.Items (I).Shape;
               Rows : constant Unsigned_32 := U32;
               Cols : constant Unsigned_32 := U32;
               Len  : constant Stream_Element_Offset := 3 * 4 * Stream_Element_Offset (Numel (S));
            begin
               if Rows /= Unsigned_32 (S.Rows) or else Cols /= Unsigned_32 (S.Cols) then
                  raise Format_Error with Path & ": parameter" & I'Image & " has another shape";
               end if;
               if not Need (Len) then
                  raise Format_Error with Path & ": truncated";
               end if;
               At_I := At_I + Len;
            end;
         end loop;
         if At_I /= B'Last + 1 then
            raise Format_Error with Path & ": trailing data";
         end if;
         At_I := Start;
      end;
      for P of St.Items loop
         At_I := At_I + 8;
         Fill (P.Value);
         Fill (P.M);
         Fill (P.V);
         P.Grad.all := [others => 0.0];
      end loop;
      St.Steps := Natural (Steps);
      Free_Buffer (B);
   exception
      when others =>
         if Is_Open (F) then
            Close (F);
         end if;
         Free_Buffer (B);
         raise;
   end Load;

   --------------------------------------------------------------- savers

   function Numbered (Base : String; N : Positive) return String is
      Img : constant String := N'Image;
      Num : constant String := Img (Img'First + 1 .. Img'Last);
      Pad : constant String (1 .. Natural'Max (0, 4 - Num'Length)) := [others => '0'];
   begin
      return Base & "-" & Pad & Num & Ext;
   end Numbered;

   --  The highest N for which Base-N.dsc exists, 0 when none does.
   function Highest (Base : String) return Natural is
      use Ada.Directories;
      Slash  : Natural := 0;
      Best   : Natural := 0;
      Search : Search_Type;
      Item   : Directory_Entry_Type;
   begin
      for I in Base'Range loop
         if Base (I) = '/' then
            Slash := I;
         end if;
      end loop;
      declare
         Dir    : constant String := (if Slash = 0 then "." else Base (Base'First .. Slash));
         Prefix : constant String := Base (Slash + 1 .. Base'Last) & "-";
      begin
         if not Exists (Dir) then
            return 0;
         end if;
         Start_Search (Search, Dir, Prefix & "*" & Ext, [Ordinary_File => True, others => False]);
         while More_Entries (Search) loop
            Get_Next_Entry (Search, Item);
            declare
               Name : constant String := Simple_Name (Item);
               Mid  : constant String :=
                 Name (Name'First + Prefix'Length .. Name'Last - Ext'Length);
            begin
               if Mid'Length > 0 and then (for all C of Mid => C in '0' .. '9')
                 and then Mid'Length <= 9
               then
                  Best := Natural'Max (Best, Natural'Value (Mid));
               end if;
            end;
         end loop;
         End_Search (Search);
      end;
      return Best;
   end Highest;

   function Open (Base : String; Mode : Save_Mode) return Saver is
   begin
      return (Base   => To_Unbounded_String (Base),
              Mode   => Mode,
              Number => (if Mode = Per_Session then Highest (Base) + 1 else 0),
              Last   => Null_Unbounded_String);
   end Open;

   procedure Save (S : in out Saver; St : Store) is
      Base : constant String := To_String (S.Base);
   begin
      case S.Mode is
         when Overwrite =>
            S.Last := To_Unbounded_String (Base & Ext);
         when Per_Session =>
            S.Last := To_Unbounded_String (Numbered (Base, S.Number));
         when Per_Save =>
            S.Number := Highest (Base) + 1;
            S.Last := To_Unbounded_String (Numbered (Base, S.Number));
      end case;
      Save (St, To_String (S.Last));
   end Save;

   function Last_Written (S : Saver) return String is (To_String (S.Last));

   function Latest (Base : String) return String is
      N : constant Natural := Highest (Base);
   begin
      if N > 0 then
         return Numbered (Base, N);
      elsif Ada.Directories.Exists (Base & Ext) then
         return Base & Ext;
      else
         return "";
      end if;
   end Latest;

   procedure Free_Buffer (B : in out Buffer) is
      procedure Free is new Ada.Unchecked_Deallocation (Stream_Element_Array, Buffer);
   begin
      Free (B);
   end Free_Buffer;

end Discere.Persist;
