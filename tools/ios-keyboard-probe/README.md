# iOS keyboard probe

A keyboard extension that opens `mitsume-v1-nano`, types the 100 sentences of `crates/mitsume-ggml/tests/data/nano_live.tsv`
and shows its physical footprint, what the system still allows it, the latency, and how many texts differ from the Mac's.

`MITSUME_NANO_MODEL=<dir> ./build.sh` (needs XcodeGen), then run the `MitsumeProbe` scheme. If the system kills the
extension, the next launch shows the last stage it reached. Release builds only: the numbers are for those.

The results are also kept in the extension's preferences:

```bash
xcrun devicectl device copy from --device <udid> --domain-type appDataContainer \
  --domain-identifier cat.natsuneko.mitsume-probe.keyboard \
  --source Library/Preferences/cat.natsuneko.mitsume-probe.keyboard.plist --destination probe.plist && plutil -p probe.plist
```
