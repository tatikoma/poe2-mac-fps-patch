# PoE2 Mac FPS Patch

Path of Exile 2 on a Mac can drop to single-digit frame rates in fights with
lots of particle effects. Lowering the graphics settings doesn't help. I wrote
this small library to fix that in the native Steam client on Apple Silicon.

This is unofficial and not affiliated with Grinding Gear Games.

On my MacBook Pro (M1 Max), the fight with Vornas, the Fell Flame went from
7-9 FPS to about 80 with the same settings:

|                                | without the fix | with the fix |
|--------------------------------|-----------------|--------------|
| Vornas fight, average          | 7-9 FPS         | 81 FPS       |
| worst half minute of the fight |                 | 58 FPS       |
| GPU time per frame, median     | 75-122 ms       | 14 ms        |

It does little for towns. They're slow for other reasons.

## Why it happens

The game updates GPU particles in compute passes, with around 120 small
dispatches in each pass. They all go to a serial compute encoder, so the GPU
finishes one before starting the next. On my machine, that takes about
48 microseconds per dispatch and close to 6 ms per pass. As frame time goes
up, the game runs more of these passes per frame, so once a fight gets heavy,
the frame rate spirals down.

Most of these dispatches don't depend on each other. The library records each
of the game's compute passes and hands it to Metal on a concurrent encoder
(`MTLDispatchTypeConcurrent`), with a memory barrier before every dispatch
that needs to stay in order. There are two steps to deciding which dispatches
can run together:

1. Ahead of time, `shaders.py` disassembles the game's compute shaders and
   checks every memory access. A shader passes if its ordinary stores write
   to the particle owned by that thread, its ordinary loads from the particle
   buffer read that same particle, and all its other writes are commutative
   atomics on the shared grid whose results aren't used for anything else.
   Of the 30,467 compute shaders in the current game build, 30,265 pass. Their
   hashes and buffer layouts are in `independent.allow`.
2. At run time, the library checks each dispatch's bindings. Every buffer a
   dispatch writes to must be declared by the pass and must not be read by
   neighbouring dispatches. Each emitter can appear only once in a group,
   and the emitters' particle ranges must not overlap.

Anything the library doesn't recognise stays in its original order. If a
command buffer containing a converted pass fails, the library stops converting
passes for the rest of the session.

## Requirements

By default, the library only turns itself on for the setup I could test.
Everywhere else, it stays off and the game runs as usual.

- Apple M1 Max (other Apple Silicon chips are untested; see
  [below](#other-apple-silicon-chips))
- Path of Exile 2 from Steam, installed in the default Steam library
- game client 1.0.0cc (Steam build 27491293, 18 December 2026)
- macOS 13 or later (I run 26.6)

After a game update, it stays off until the client hash and shader list in
this repository are updated for the new build.

## Install

1. Quit the game, download `poe2-mac-fps-patch.zip` from the
   [latest release](../../releases/latest), and unpack it.
2. Move the `poe2-mac-fps-patch` folder into `/Users/Shared`. In Finder,
   choose Go > Go to Folder and enter `/Users/Shared`.
3. In Steam, right-click Path of Exile 2, choose Properties > General, and
   paste this into Launch Options:

       /bin/sh /Users/Shared/poe2-mac-fps-patch/run.sh %command%

Start the game from Steam as usual. If you already have launch options, keep
them after `%command%`.

You can put the folder somewhere else, but not in Downloads, Desktop or
Documents: macOS restricts access to those folders. Update the launch line with
the full path, and put that path in double quotes if it contains spaces.

## Check that it's working

After a session, open `last-run.log` in the patch folder to see the library's
output:

- `TownMetal ready fast=1`: the patch is active. The `TownFast` lines that
  follow are counters; `converted=` is the number of compute passes converted
  to concurrent encoding.
- `TownMetal inactive, client mismatch`: the game build isn't supported, or
  the game wasn't started by Steam from its default library. The library did
  nothing.
- `TownMetal unavailable`: the chip isn't an M1 Max and `--any-chip` wasn't
  used (see the next section), or a start-up check failed. The library did
  nothing.
- `TownMetal ready fast=0`: `independent.allow` is missing or damaged, so
  nothing runs concurrently.

## Other Apple Silicon chips

I only have an M1 Max, so by default that is still the only chip the library
turns itself on for. Nothing in the library is specific to that chip, though.
As far as I can tell, the game client and its shaders are the same on every
Apple Silicon Mac, and the library finds the Metal classes it needs at run
time. I expect it to work on other M-series chips, but I haven't been able to
test that.

To try it on another chip, add `--any-chip` to the launch line:

    /bin/sh /Users/Shared/poe2-mac-fps-patch/run.sh --any-chip %command%

`last-run.log` then has the line `TownMetal experimental, untested GPU:`
followed by the name of your chip, and then the usual lines. It may help, do
nothing, or crash the game. If you try it, please open an issue and tell me
which chip you have, what the log says, and how the frame rate changed, good or
bad.

## Uninstall

Clear the Launch Options field in Steam, then delete the folder. Nothing else
was installed. If the game ever fails to start from Steam, clear that field.

## What it changes

- No game files are changed. Steam runs `run.sh`, which starts the game with
  `TownMetal.dylib` inserted for that launch only, using
  `DYLD_INSERT_LIBRARIES`. If the library can't be loaded, `run.sh` starts the
  game without it.
- The library wraps a handful of Metal methods. It reads the game's Metal
  calls, the binding tables they point to, and the compiled shaders passed to
  Metal. It does not read or write game state, input, network traffic or
  anything related to your account.
- The Steam overlay is off while the launch option is set.

This is still a third-party change to how the client runs. It's not endorsed
by Grinding Gear Games and may be against the Terms of Use. Use it at your own
risk.

## Build from source

To build it, you need the Xcode Command Line Tools:

    make

This produces `TownMetal.dylib`. Use `make dist` to pack the release archive.

`TownMetal.mm` contains the entry point and the game build, launch and GPU
checks. `Batch.hpp` batches the declarations for resources that a pass only
reads, instead of making a call for each resource. `Fast.hpp` contains the
recording encoder and the run-time checks.

The shader list is specific to one game build. To regenerate it:

    python3 shaders.py --shipped    # the shaders that ship with the game, about ten minutes
    python3 shaders.py              # the ones the game compiled on this Mac

This requires `llvm-dis` from Homebrew LLVM. For `--shipped`, it also needs an
Oodle decoder at `tools/libooz.dylib` (I use the open-source ooz; see
`bundles.py`).

For another game build or chip, change `supportsClient` and `chipAllowed` in
`TownMetal.mm`.

## License

MIT. See `LICENSE`.
