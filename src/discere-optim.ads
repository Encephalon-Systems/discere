--  Optimisers over every parameter in a Store, as candle_nn::optim: plain
--  SGD, and AdamW with decoupled weight decay and bias correction.
with Discere.Params; use Discere.Params;

package Discere.Optim is

   procedure SGD_Step (St : in out Store; Learning_Rate : Real);

   type AdamW is record
      Learning_Rate : Real := 0.001;
      Beta_1        : Real := 0.9;
      Beta_2        : Real := 0.999;
      Epsilon       : Real := 1.0E-8;
      Weight_Decay  : Real := 0.01;
   end record;

   procedure Step (Opt : AdamW; St : in out Store);

end Discere.Optim;
