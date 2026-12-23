#!/bin/sh
# Starts Path of Exile 2 with the fix. Steam runs this file through the launch
# option
#     /bin/sh /Users/Shared/poe2-mac-fps-patch/run.sh %command%
# If anything is not as expected, the game starts without the fix.

# The game gets only this library; the helper programs below get no inserted
# libraries. Some of them cannot start with the libraries Steam puts in this
# variable.
unset DYLD_INSERT_LIBRARIES

case $0 in
    */*) here=${0%/*} ;;
    *)   here=. ;;
esac
here=$(cd "$here" 2>/dev/null && pwd -P)
library=$here/TownMetal.dylib
log=$here/last-run.log

# Steam hands over the game's .app bundle, or its executable, and the arguments.
if [ $# -eq 0 ]; then
    echo "run.sh: no game given. Put this file in the Steam launch options, followed by %command%." >&2
    exit 64
fi
target=${1%/}
shift
case $target in
    *.app)
        client="$target/Contents/MacOS/Path of Exile 2"
        if [ ! -f "$client" ]; then
            client=$target/Contents/MacOS/$(/usr/bin/defaults read "$target/Contents/Info" CFBundleExecutable 2>/dev/null)
        fi
        cd "${target%/*}" 2>/dev/null ;;
    *)
        client=$target ;;
esac
if [ ! -f "$client" ] || [ ! -x "$client" ]; then
    # Not something this script knows. Let macOS open what Steam passed.
    exec /usr/bin/open -W "$target" --args "$@"
fi

# Keep only library-related lines, not the rest of the game's output.
[ -n "$here" ] || log=/dev/null
if ! echo "run.sh: $(/bin/date '+%Y-%m-%d %H:%M:%S')" 2>/dev/null >"$log"; then
    log=/dev/null
fi

# Steam sets the app ID in the environment. The library stays disabled without
# it, so record its absence in the log.
if [ "${SteamAppId:-}" != 2694490 ]; then
    echo "run.sh: not started by Steam as Path of Exile 2 (SteamAppId is ${SteamAppId:-not set}). The fix stays off." >>"$log"
fi

if [ -z "$here" ] || [ ! -f "$library" ]; then
    echo "run.sh: TownMetal.dylib is missing. The game starts without the fix." >>"$log"
    exec "$client" "$@"
fi

# macOS marks downloaded files and refuses to load a marked library.
/usr/bin/xattr -d com.apple.quarantine "$library" 2>/dev/null

# The loop leaves a marker when macOS rejects the library and the game exits
# immediately, before startup completes.
mark=${TMPDIR:-/tmp}/poe2-mac-fps-patch.$$
/bin/rm -f "$mark"
started=$(/bin/date +%s)
DYLD_INSERT_LIBRARIES=$library POE2_TOWN_METAL=fast SteamNoOverlayUI=1 "$client" "$@" 2>&1 >/dev/null |
    while IFS= read -r line; do
        case $line in
            dyld*"terminating because inserted dylib"*)
                echo refused 2>/dev/null >"$mark"
                printf '%s\n' "$line" ;;
            Town*|dyld*)
                printf '%s\n' "$line" ;;
        esac
    done >>"$log"

if [ -f "$mark" ]; then
    /bin/rm -f "$mark"
    if [ $(( $(/bin/date +%s) - started )) -lt 20 ]; then
        echo "run.sh: the library could not be loaded. The game starts without the fix." >>"$log"
        exec "$client" "$@"
    fi
fi
exit 0
