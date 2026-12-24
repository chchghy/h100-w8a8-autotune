#!/usr/bin/env python3
"""Compatibility entry point for toolkit.py process-asm."""

import sys

import toolkit


if __name__ == "__main__":
    sys.argv = [sys.argv[0], "process-asm", *sys.argv[1:]]
    toolkit.main()
