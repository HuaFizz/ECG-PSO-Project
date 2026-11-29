"""Command-line entry point; run from an activated Python 3.11+ environment."""
import argparse
import sys
from ecg_pso.data import load_config, resolve_output
from ecg_pso.pipeline import calibrate, check, evaluate, robustness


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check", "calibrate", "evaluate", "run", "robustness", "sensitivity"])
    parser.add_argument("--config", default="configs/demo.json")
    args = parser.parse_args()
    cfg = load_config(args.config)

    def progress(iteration, snapshot):
        print(f"PSO iteration {iteration:2d}: calls={snapshot['evaluations']:4d}, calibration NMSE={snapshot['score']:.8f}", flush=True)

    if args.command == "check":
        print(check(cfg).to_string(index=False))
    elif args.command in ["calibrate", "run"]:
        model = calibrate(cfg, callback=progress)
        print("Calibration complete; frozen PSO cutoff Hz:", model["methods"]["pso"]["position"])
        if args.command == "run":
            data = evaluate(cfg, model)
            print(data.groupby("method")[["output_snr_db", "snr_gain_db", "nmse"]].mean().round(5))
    elif args.command == "evaluate":
        data = evaluate(cfg)
        print(data.groupby("method")[["output_snr_db", "snr_gain_db", "nmse"]].mean().round(5))
    else:
        print(robustness(cfg, sensitivity=args.command == "sensitivity").to_string(index=False))
    print("Output:", resolve_output(cfg))


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
