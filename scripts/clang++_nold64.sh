#!/bin/bash
# Wrapper: pytensor wrongly appends "-ld64" on macOS>=15 (cmodule.py:2386). This
# Xcode's linker has neither -ld64 nor -ld_classic (classic ld removed), so we
# simply drop "-ld64" and use the default linker.
args=()
for a in "$@"; do
  if [ "$a" != "-ld64" ]; then args+=("$a"); fi
done
exec /usr/bin/clang++ "${args[@]}"
