--  Saving and restoring what a Store has learned: every parameter's value,
--  AdamW's two moments, and the optimiser's step count, which is all that
--  is needed to resume training exactly. Gradients are not saved; they are
--  rebuilt by every step.
--
--  The file is portable: a magic string, then little-endian integers and
--  IEEE single-precision values, so a file written on one machine loads on
--  any other. A save is written to a temporary file beside the target and
--  then moved into place, so a crash during a save leaves the previous file
--  intact.
--
--  Three ways to keep saves (Save_Mode):
--
--    Overwrite    one file, Base & ".dsc", rewritten at every save;
--    Per_Session  one file per session, Base & "-0001.dsc", "-0002.dsc", ...:
--                 the number is chosen when the session's Saver is opened,
--                 and every save in that session rewrites that file;
--    Per_Save     a new numbered file at every save, so each one is kept.
with Discere.Params; use Discere.Params;
private with Ada.Strings.Unbounded;

package Discere.Persist is

   Format_Error : exception;

   --  Write St to Path.
   procedure Save (St : Store; Path : String);

   --  Restore Path into St, which must already hold the same parameters in
   --  the same order and shapes (the model's constructor makes them).
   --  Values, moments and the step count are replaced; gradients are zeroed.
   --  Raises Format_Error, leaving St unchanged, if the file does not match.
   procedure Load (St : in out Store; Path : String);

   type Save_Mode is (Overwrite, Per_Session, Per_Save);

   type Saver is private;

   --  A place to save under Base (a path without extension).
   function Open (Base : String; Mode : Save_Mode) return Saver;

   --  Save St as the Saver's mode says.
   procedure Save (S : in out Saver; St : Store);

   --  The file the last Save wrote ("" before the first).
   function Last_Written (S : Saver) return String;

   --  The newest file saved under Base in any mode ("" when there is none):
   --  the highest number if numbered files exist, else Base & ".dsc".
   function Latest (Base : String) return String;

private

   use Ada.Strings.Unbounded;

   type Saver is record
      Base   : Unbounded_String;
      Mode   : Save_Mode := Overwrite;
      Number : Natural := 0;   --  the session's (or last save's) file number
      Last   : Unbounded_String;
   end record;

end Discere.Persist;
