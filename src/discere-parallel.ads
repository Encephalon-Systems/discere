--  Work split across threads. Discere uses half the machine's physical
--  cores, and at least one thread: the rest are left to the program and the
--  system. Results do not depend on the number of threads: every kernel
--  gives each thread its own rows to write, and every sum is still added in
--  the same order, so one thread and many give the same bits.
package Discere.Parallel is

   --  Physical cores: distinct (package, core) pairs in Linux's
   --  /sys/devices/system/cpu, so a core's second hardware thread is not
   --  counted. Where that cannot be read, the processors the runtime sees.
   function Physical_Cores return Positive;

   --  The threads Discere works with: Physical_Cores / 2, at least 1.
   function Threads return Positive;

   --  Use N threads instead (a test comparing 1 with many, or a program
   --  sharing the machine). Not while a For_Each is running.
   procedure Set_Threads (N : Positive);

   --  Calls Work (Lo, Hi) on disjoint, contiguous parts of First .. Last that
   --  together cover it, each part on its own thread, and returns when every
   --  part is done. An exception raised by any part is raised here once all
   --  parts have stopped. Per_Item estimates the arithmetic for one index:
   --  when the whole is small, threads would cost more than they save, and
   --  the calling thread does it all.
   procedure For_Each
     (First, Last : Natural;
      Work        : not null access procedure (Lo, Hi : Natural);
      Per_Item    : Long_Long_Integer := 1);

   --  Below this much arithmetic (Per_Item times the indices) the work is
   --  done on the calling thread.
   Min_Work : constant := 65_536;

end Discere.Parallel;
