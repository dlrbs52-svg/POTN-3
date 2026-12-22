# -*- coding: utf-8 -*-
"""Centralised path configuration for the POTN-3 release scripts.

The analysis scripts were written with a hard-coded project root (E:\\POTN-3).
This module collects every absolute path in one place so they can be pointed at
another machine by setting the environment variable POTN3_DATA_ROOT.

    set POTN3_DATA_ROOT=D:\\my_copy_of_potn3      (Windows CMD)
    $env:POTN3_DATA_ROOT = "D:\\my_copy_of_potn3"  (PowerShell)
    export POTN3_DATA_ROOT=/path/to/potn3          (Linux/macOS)

IMPORTANT: this release ships only dataset/, model/ and notebook/. The PDB/
structures, esm2_cache/, graph caches and the _build/ helper modules are NOT
included (several GB). The scripts below therefore need a full POTN-3 data
directory to run; they are provided for reproducibility, not as a standalone
demo. No algorithm or parameter was changed for this release.
"""
import os

# Root of the full POTN-3 data tree (PDB/, esm2_cache/, _build/, input CSV, ...).
DATA_ROOT = os.environ.get("POTN3_DATA_ROOT", r"E:\POTN-3")

# Root of this release package (contains dataset/ and model/).
PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(PKG_ROOT, "dataset")
MODEL_DIR = os.path.join(PKG_ROOT, "model")

# Frequently used inputs from the full data tree.
INPUT_CSV = os.path.join(DATA_ROOT, "input_filtered.csv")
PDB_DIR = os.path.join(DATA_ROOT, "PDB")
BUILD_DIR = os.path.join(DATA_ROOT, "_build")
ESM2_CACHE = os.path.join(DATA_ROOT, "esm2_cache", "esm2_embeddings_v2.npz")
GRAPH_CACHE = os.path.join(DATA_ROOT, "graph_cache.pt")
BINDING_ENERGY = os.path.join(DATA_ROOT, "binding_energies_PDB-6.csv")
SPLIT811_JSON = os.path.join(BUILD_DIR, "_split811_main.json")
