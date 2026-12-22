Copies of `libquant/lq_ggml_{planes.h,planes.cpp,port.h,tables.cpp}` from Radiance v2.9.0
(acd90986, https://codeberg.org/StillDeadcode/radiance). `LICENSE.radiance` is that repository's
licence; `lq_ggml_port.h` and `lq_ggml_tables.cpp` also carry the ggml authors' MIT notice.
The SDK does not install them, so plugins that need llama.cpp's block planes compile them in.

One file is changed, `lq_ggml_planes.cpp`: it adds pack functions for q4_K, iq4_xs, iq2_s and
iq3_s, q4_0, q5_0, q3_K, iq2_xs and iq1_m, and the whole of Q2_0 (planes, encoding, pack). Radiance names a GGUF type only when it can
pack it back, and P3's layout hook needs the same functions.
