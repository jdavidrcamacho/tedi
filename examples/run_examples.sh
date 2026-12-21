#!/bin/bash
set -eu

verbose=false
while getopts "hv" option; do
    case "$option" in
        h) echo "Usage: $0 [-v]"; exit 0 ;;
        v) verbose=true ;;
        *) exit 2 ;;
    esac
done

for file in examples/*.py; do
    [[ "$file" == examples/__init__.py ]] && continue
    if "$verbose"; then
        poetry run python "$file"
    else
        poetry run python "$file" > /dev/null
    fi
    echo "Passed $file"
done
