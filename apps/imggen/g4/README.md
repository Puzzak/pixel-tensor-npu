# sd_gen on the Tensor G4 (Pixel 9)

`npu_g6.h` in this folder puts the small API that `sd_gen.c` uses on top of `libnpu_g4`. `sd_gen.c` itself is the same file as for the G6.

```sh
# from the root of this repo, in Termux
cc -O2 -I apps/imggen/g4 -I g4/include -o sd_gen_g4 apps/imggen/sd_gen.c g4/src/npu_g4.c -ldl -lm -lz
# in the folder of the model, with or without root (https://huggingface.co/xThr45hx/SD15-Hyper4-Tensor_G4)
./sd_gen_g4 --models . --unet unet --vae taesd --clip clip -p "a red fox in a snowy forest" --seed 42 -o fox.png
```

- A program folder holds `program.dgc0`, or a model cut into `p00.dgc0`, `p01.dgc0`, ... that are linked by tensor name. `unet/` is 22 programs, `unet_one/` is the same model as one program (slower).
- `clip/tokemb.bin` is the token embedding table. The lookup runs on the CPU, the rest of the text encoder on the NPU.
- `SD_PROF=1` prints the time of every piece.
