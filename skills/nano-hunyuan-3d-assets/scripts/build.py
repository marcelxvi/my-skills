"""Build a plush candidate from a project's species profile in Blender."""
import argparse
import importlib.util
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from templates import build_species_template as builder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--work", type=Path)
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--frame", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    module_spec = importlib.util.spec_from_file_location("species_profile", args.profile.resolve())
    if module_spec is None or module_spec.loader is None:
        parser.error("Provide a Python species profile.")
    profile = importlib.util.module_from_spec(module_spec)
    sys.modules[module_spec.name] = profile
    module_spec.loader.exec_module(profile)
    builder.configure(profile.SPECIES_ID, args.seed, project=args.project, work_dir=args.work,
                      spec_path=args.spec, frame_path=args.frame, **profile.SETTINGS)
    builder.main(profile)


if __name__ == "__main__":
    main()
