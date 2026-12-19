# Host and guest boundaries

Puffin runs locally on a CPU using NumPy. No remote model is contacted by the CLI. The [Emperor record scripts](emperor/) score ownership decisions and count distillation targets without Python. The separate optional x86-64 [Emperor](https://github.com/KirtusJ/emperor-lang) adapter only selects from weighted integer tickets. The tensors, vocabulary and probability distribution are identical with that option.

## Tailorbird trial

[Tailorbird](https://github.com/KirtusJ/tailorbird) is a separate PCP-OS application. In the [measured model-free image](tailorbird.json) it reported `no model service channel` 47 ms after the application launch line. The guest stopped immediately afterward. Firmware and OS boot took 14.703 seconds in that run. Both measurements use the host clock and periodically sampled serial output.

The image has no usable model channel. There is no demonstration of Puffin inference in Tailorbird and no estimate of token throughput in the guest. A future adapter should make the model identity and context available to the caller, bound each request and preserve exact generation stops and output bytes. Keep a startup watchdog for a missing or slow service. The [workshop UI](../workshop/pcpos/README.md) exercises a different, guided task.

## Run the bounded check

Use a provisioned PCP-OS research environment with `vm/pcp-research.raw`, the EDK2 files in `vm/firmware`, the trusted `vm/desktop.py` QMP helper, QEMU and Python with pyfatfs. The VM folder path is the argument. Set `PCP_QEMU` for a custom emulator path. No virtual disk, firmware or prebuilt model worker is included.

~~~sh
python integrations/guest.py /path/to/vm
~~~

The [launcher](guest.py) verifies the base and the kernel file, sets the auto-launch program on a temporary copy, runs it in snapshot mode with networking disabled and verifies the loaded image and program in the serial record. It imposes a separate OS boot timeout and a 2.5-second application deadline. The recorded kernel image measurement differs from the digest of the ELF container. The launcher checks both. It cleans up its own guest without touching a running desktop. The art mode uses an independent rendering deadline and never starts Tailorbird.

The guest shares its host CPU and emulator. Timing is descriptive and the isolation does not provide an independent physical calibration.
