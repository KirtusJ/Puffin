# RoBird on PCP-OS

This is a keyboard application with a reading view and a command console. It runs offline. Both views use the same [guided model](../paragraph/README.md). The larger [direct-text transformer](../../transformer/README.md) runs on the host.

![RoBird reading view in the booted guest](screens/reading.png)

Run shell commands from the `workshop/` directory.

## Use

Enter `kite Mira 17` to reproduce the example. A topic alone uses Mira and seed 17. A name accepts 1–12 ASCII letters. A seed accepts 1–4 decimal digits from 1 to 9999. Tokens are separated by single spaces. Typing after a successful submission replaces that request. A cursor key permits editing it.

| Key | Action |
|---|---|
| Enter | Run the command |
| Up or Down | Select the adjacent topic, then press Enter to write |
| Tab | Regenerate the last accepted topic and name at the next seed |
| Left, Right, Home, End | Move within the command |
| Backspace, Delete | Remove a character |
| F1, F2, F3 | Toggle help, switch views, clear the command |
| Esc | Exit the application |
| F10 | Run the diagnostic panel and send generated text to the guest console log |

The commands `next`, `help`, `clear`, `gui`, `cli` and `quit` work in both views. The command `clear` also removes the shown story. The console is an interactive in-guest command line. It uses the framebuffer and keyboard, without requiring a guest shell.

![Command console in the same guest](screens/console.png)

## Build and test

The tested environment is a Windows x86-64 host with Python 3.14, pyfatfs, Pillow, clang, lld, QEMU, UEFI firmware and a provisioned PCP-OS research work directory. The application uses the standard library for the launch path. The display test also uses Pillow. The guest does not run Python. Use the same research disk identified by the [record](guest.json), a sibling tools/qemu directory, and vm/desktop.py with its QMP helper. The repository contains application source and assets. The OS and VM distribution are separate.

```sh
python pcpos/build.py --work PATH_TO_WORK
python -O pcpos/check.py
python pcpos/run.py --work PATH_TO_WORK --check
python pcpos/run.py --work PATH_TO_WORK
python pcpos/run.py --work PATH_TO_WORK --cli
```

To link just the executable, use `python pcpos/build.py --elf-only` on a supported x86-64 build host. The full build verifies the base digest and edits a copy at out/paragraph/RoBird.raw. It links a 64-bit freestanding ELF and verifies that the six Emperor images and compact engine bytes occur in it. Each launch has a private firmware variable file, a snapshot disk and no network interface. The guest keeps the current request only in RAM. Automated checks use disposable logs and save results to out/paragraph on the host. Commands and responses are sent to the local VM serial console. Avoid sensitive text.

## Execution boundary

The [editor](images/line.emp), [parser](images/parse.emp), [state update](images/state.emp), [readout](images/weight.emp), [choice](images/pick.emp) and [sentence expansion](images/write.emp) are Profile 1 programs. Each story uses one adjective selection followed by four phases of two state tiles, four readout tiles, one weighted choice and one expansion. That is 33 calls, excluding input processing. [The application](app.c) owns the buffers, calls, event routing, command effects, system calls and rendering. [The screen](view.h) uses native raster operations and a glyph atlas. The two inference tiles and keyboard editor come from [Emperor](https://github.com/KirtusJ/emperor-lang/tree/10dbab7d3184ca0c916beda618f371a4f2df9641/library). [The three application emitters](emit.py) reproduce the other images.

The model weights, clauses, topics, atlas and images are build inputs. The executable embeds test requests and uniform-control flags, without embedding an answer file. On [guest replay](guest.json), the harness read all 160 generated strings from the serial log, compared them with [the portable implementation](../paragraph/story.py), verified kernel and application identity, checked keyboard interactions, and required exit status zero and an unchanged base. The [native checks](native.json) exercise other boundaries. The tests share the same scene data. Matching output establishes agreement on this panel and cannot validate literary quality.

The included [atlas](fonts/atlas.bin) uses Source Sans 3 glyphs under the [SIL Open Font License](fonts/LICENSE.md). The [offline atlas generator](fonts/bake.py) expects the Regular, Semibold and Bold TTF files in one directory. Font files are unnecessary for launching or rebuilding the checked executable.
