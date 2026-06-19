#!/usr/bin/env python3
"""Normalize an mlir2json JSON file for comparison.

Reads a JSON file, recursively drops every "location" field (these embed
source paths and line numbers that legitimately differ across round-trips),
and re-emits the result canonically (sorted keys) so the comparison is
structural rather than dependent on the printer's formatting.
"""
import json
import sys


def strip_locations(value):
    if isinstance(value, dict):
        return {k: strip_locations(v) for k, v in value.items() if k != "location"}
    if isinstance(value, list):
        return [strip_locations(v) for v in value]
    return value


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: strip_locations.py <file.json>")
    with open(sys.argv[1]) as f:
        data = json.load(f)
    json.dump(strip_locations(data), sys.stdout, sort_keys=True, indent=2)


if __name__ == "__main__":
    main()
