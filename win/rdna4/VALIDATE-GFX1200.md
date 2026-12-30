# Checking Brilliance on an RX 9060 (gfx1200) card

Use the [RDNA4 validation guide](VALIDATE-RDNA4.md) for the RX 9060 and RX 9070
series. Both editions serve these Preview cards. **Full** includes the validation
scripts and device test.

If you have instructions for 0.4.5, `tools\validate-gfx1200.ps1` still forwards
the same arguments to `tools\validate-rdna4.ps1` and returns its exit code.
Run either command once. There is no second test.

1. Follow the [safety rules](VALIDATE-RDNA4.md#for-a-coding-agent-the-rules)
   and [prepare the card](VALIDATE-RDNA4.md#1-before-you-start). Keep one GPU
   process per card. Let the kit run its named cases. Never force a process to stop.
2. [Run the kit](VALIDATE-RDNA4.md#3-run-the-kit) from the extracted Full package.
   The card check needs no download. For a chat check, start with MiniCPM5-2B.
   Skip Qwen4 on an 8 GB card.
3. [Review the report](VALIDATE-RDNA4.md#4-read-the-report-then-file-it).
   For an RX 9060 the kit prints a link to the **gfx1200 validation** issue form.
   Keep raw logs private.

Agents must ask before each download and leave submission to the user.
