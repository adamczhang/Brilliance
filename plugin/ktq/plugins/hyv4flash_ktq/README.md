# Hy4.1 Flash KTQ on Windows

Use `hyv4flash_ktq.dll` with `ktqi`, `libr4d_hy4flash` and the stock kernels
for the Dyluhn M350 container. It includes DFly2.1, a BF16 vision tower
and four lossless block-coded Engram tables. Set `num-speculative-tokens`
to `auto` to let the model specify its maximum draft depth. Use the default
`disk` placement for the tables. Set `vision-tower-placement` to `ram`
to keep the vision weights in system memory.

The unquantized source tag alone cannot distinguish the packed model from
the native Hy4 family. The first Engram weight identifies the packed format.
Native INT4 and legacy EXL3 keep using `hyv4flash.dll`. See the
[source map](../../UPSTREAM.md) for the plugin version and Windows changes.
