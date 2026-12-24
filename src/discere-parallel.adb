with Ada.Exceptions;
with Ada.Strings.Fixed;
with Ada.Text_IO;
with System.Multiprocessors;

package body Discere.Parallel is

   --  The first line of a small text file, or "" when it cannot be read.
   function First_Line (Path : String) return String is
      use Ada.Text_IO;
      F : File_Type;
   begin
      Open (F, In_File, Path);
      declare
         Line : constant String := (if End_Of_File (F) then "" else Get_Line (F));
      begin
         Close (F);
         return Line;
      end;
   exception
      when others =>
         if Is_Open (F) then
            Close (F);
         end if;
         return "";
   end First_Line;

   function Count_Physical return Positive is
      use System.Multiprocessors;
      Logical : constant Positive := Positive (Number_Of_CPUs);
      Seen    : array (1 .. Logical) of Long_Long_Integer := [others => -1];
      Found   : Natural := 0;
   begin
      for Cpu in 0 .. Logical - 1 loop
         declare
            Dir  : constant String :=
              "/sys/devices/system/cpu/cpu" & Ada.Strings.Fixed.Trim (Natural'Image (Cpu), Ada.Strings.Left)
              & "/topology/";
            Core : constant String := First_Line (Dir & "core_id");
            Pack : constant String := First_Line (Dir & "physical_package_id");
            Key  : Long_Long_Integer;
         begin
            if Core = "" or else Pack = "" then
               return Logical;   --  not Linux, or a CPU without topology
            end if;
            Key := Long_Long_Integer'Value (Pack) * 2 ** 20 + Long_Long_Integer'Value (Core);
            if (for all I in 1 .. Found => Seen (I) /= Key) then
               Found := Found + 1;
               Seen (Found) := Key;
            end if;
         end;
      end loop;
      return Positive'Max (Found, 1);
   exception
      when Constraint_Error =>
         return Logical;   --  a file that did not hold a number
   end Count_Physical;

   Cores : constant Positive := Count_Physical;
   Used  : Positive := Positive'Max (Cores / 2, 1);

   function Physical_Cores return Positive is (Cores);
   function Threads return Positive is (Used);

   procedure Set_Threads (N : Positive) is
   begin
      Used := N;
   end Set_Threads;

   procedure For_Each
     (First, Last : Natural;
      Work        : not null access procedure (Lo, Hi : Natural);
      Per_Item    : Long_Long_Integer := 1)
   is
      Count : constant Long_Long_Integer :=
        (if Last < First then 0 else Long_Long_Integer (Last) - Long_Long_Integer (First) + 1);
   begin
      if Count = 0 then
         return;
      end if;
      if Used = 1 or else Count = 1 or else Count * Long_Long_Integer'Max (Per_Item, 1) < Min_Work then
         Work (First, Last);
         return;
      end if;
      declare
         Parts : constant Positive := Positive (Long_Long_Integer'Min (Long_Long_Integer (Used), Count));

         --  Part P (0 .. Parts - 1) of First .. Last.
         function Lo (P : Natural) return Natural is
           (Natural (Long_Long_Integer (First) + Count * Long_Long_Integer (P) / Long_Long_Integer (Parts)));
         function Hi (P : Natural) return Natural is (Lo (P + 1) - 1);

         protected Failure is
            procedure Keep (E : Ada.Exceptions.Exception_Occurrence);
            procedure Raise_If_Any;
         private
            Any   : Boolean := False;
            Saved : Ada.Exceptions.Exception_Occurrence;
         end Failure;

         protected body Failure is
            procedure Keep (E : Ada.Exceptions.Exception_Occurrence) is
            begin
               if not Any then
                  Any := True;
                  Ada.Exceptions.Save_Occurrence (Saved, E);
               end if;
            end Keep;

            procedure Raise_If_Any is
            begin
               if Any then
                  Ada.Exceptions.Reraise_Occurrence (Saved);
               end if;
            end Raise_If_Any;
         end Failure;

         task type Worker is
            entry Start (Part : Natural);
         end Worker;

         task body Worker is
            P : Natural := 0;
         begin
            accept Start (Part : Natural) do
               P := Part;
            end Start;
            Work (Lo (P), Hi (P));
         exception
            when E : others =>
               Failure.Keep (E);
         end Worker;
      begin
         declare
            Pool : array (1 .. Parts - 1) of Worker;
         begin
            for P in Pool'Range loop
               Pool (P).Start (P);
            end loop;
            begin
               Work (Lo (0), Hi (0));
            exception
               when E : others =>
                  Failure.Keep (E);
            end;
         end;   --  waits here for every worker
         Failure.Raise_If_Any;
      end;
   end For_Each;

end Discere.Parallel;
