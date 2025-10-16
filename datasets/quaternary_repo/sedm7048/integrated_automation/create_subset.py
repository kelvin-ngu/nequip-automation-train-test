import json
import argparse
from pathlib import Path
from ase.io import iread, write


def create_chosen_and_test_extxyz(mapper_json, chosen_comps, input_file, chosen_out, test_out, test_comps=None):
    # Load mapper
    with open(mapper_json, "r") as f:
        mapper = json.load(f)["mapper"]

    # --- Collect chosen indices ---
    chosen_idx = set()
    for comp in chosen_comps:
        if comp not in mapper:
            print(f"Warning: composition {comp} not found in mapper; skipping.")
            continue
        if input_file not in mapper[comp]:
            print(f"Warning: composition {comp} has no frames for {input_file}; skipping.")
            continue
        chosen_idx.update(mapper[comp][input_file])

    if not chosen_idx:
        raise ValueError("No frames found for the requested chosen compositions!")

    # --- Determine which compositions to include in TEST ---
    if test_comps is None:
        # Default: all other compositions
        test_comps = [comp for comp in mapper if comp not in chosen_comps]
        print(f"No --test-comps provided. Using remaining compositions: {test_comps}")

    # --- Collect test indices ---
    test_idx = set()
    for comp in test_comps:
        if comp not in mapper:
            print(f"Warning: test composition {comp} not found in mapper; skipping.")
            continue
        if input_file not in mapper[comp]:
            print(f"Warning: test composition {comp} has no frames for {input_file}; skipping.")
            continue
        test_idx.update(mapper[comp][input_file])

    if not test_idx:
        raise ValueError("No frames found for the requested test compositions!")

    # --- Ensure output dirs exist ---
    Path(chosen_out).parent.mkdir(parents=True, exist_ok=True)
    Path(test_out).parent.mkdir(parents=True, exist_ok=True)

    # --- Stream through the input file once ---
    chosen_written = 0
    test_written = 0
    for i, atoms in enumerate(iread(input_file, index=":")):
        if i in chosen_idx:
            write(chosen_out, atoms, format="extxyz", append=chosen_written > 0)
            chosen_written += 1
        if i in test_idx:
            write(test_out, atoms, format="extxyz", append=test_written > 0)
            test_written += 1
        else:
            # index not in mapper (fine; skip)
            pass

    print(
        f"Done.\n"
        f"  Chosen frames: {chosen_written} → {chosen_out}\n"
        f"  Test frames:   {test_written} → {test_out}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Create chosen.extxyz (selected compositions) and test.extxyz (specific or remaining compositions)."
    )
    parser.add_argument("--mapper", required=True, help="Path to mapper JSON (e.g. MoWSSe_allxyT_mapper.json)")
    parser.add_argument("--input", required=True, help="Path to original (ext)xyz dataset file (must match mapper key)")
    parser.add_argument("--chosen-out", required=True, help="Path to save chosen extxyz file (e.g. chosen.extxyz)")
    parser.add_argument("--test-out", required=True, help="Path to save test extxyz file (e.g. test.extxyz)")
    parser.add_argument("--comps", nargs="+", required=True, help="List of compositions to include in CHOSEN")
    parser.add_argument("--test-comps", nargs="+", help="List of compositions to include in TEST (optional)")

    args = parser.parse_args()

    create_chosen_and_test_extxyz(
        mapper_json=args.mapper,
        chosen_comps=args.comps,
        input_file=args.input,
        chosen_out=args.chosen_out,
        test_out=args.test_out,
        test_comps=args.test_comps,
    )
