"""Query or benchmark a trained adaptive page reader on CPU."""
import argparse
import json
from pathlib import Path

import torch

from train_recall import PAGE, PagedReader, adaptive_budget, batch, evaluate

REFERENCE = Path(__file__).parent / "results" / "recall.json"


@torch.inference_mode()
def demo(model, thresholds, length, seed):
    rng = torch.Generator().manual_seed(seed)
    keys, values, query, pos, target = batch(rng, 1, length)
    pages = model.index(keys)
    routes = model.route(pages, query)
    budget = adaptive_budget(routes, thresholds[str(length)]).item()
    sparse, selected = model.retrieve(keys, values, query, routes, budget)
    dense, _ = model.read(keys, values, query)
    print(f"Query key {query.item()} | target digit {target.item()} | "
          f"target page {pos.item() // PAGE} (zero-based)")
    print(f"Pages read in rank order: {selected[0].tolist()}")
    print(f"Adaptive prediction {sparse.argmax(1).item()} | dense prediction {dense.argmax(1).item()}")
    route_scores = pages.shape[1]
    print(f"Adaptive scores: {route_scores} page + {PAGE * budget} record = "
          f"{route_scores + PAGE * budget} | dense scores: {length}")


def print_report(rows):
    print(f"{'Length':>6}  {'Reader':<8} {'Correct':>10} {'Accuracy':>9} "
          f"{'Page hit':>9} {'Scores/query':>12} {'Saved':>8}")
    for row in rows:
        n = row["examples"]
        length = row["length"]
        for mode, totals in row["modes"].items():
            correct = totals["correct"]
            mean = totals["scores"] / n
            print(f"{length:6}  {mode:<8} {correct:5}/{n:<4} {correct / n:9.2%} "
                  f"{totals['included'] / n:9.2%} {mean:12.2f} {1 - mean / length:8.2%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=REFERENCE)
    commands = parser.add_subparsers(dest="command", required=True)
    sample = commands.add_parser("demo", help="inspect one random query")
    sample.add_argument("--length", type=int, choices=(16, 32, 64), default=32)
    sample.add_argument("--seed", type=int, default=42)
    benchmark = commands.add_parser("benchmark", help="evaluate all four readers on fresh draws from the test seed")
    benchmark.add_argument("--verify", action="store_true", help="fail if raw totals differ from the checkpoint report")
    args = parser.parse_args()

    torch.set_num_threads(2)
    artifact = json.loads(args.checkpoint.read_text())
    model = PagedReader()
    model.load_state_dict({name: torch.tensor(data) for name, data in artifact["weights"].items()})
    model.eval()
    if args.command == "demo":
        demo(model, artifact["thresholds"], args.length, args.seed)
    else:
        rows = evaluate(model, artifact["thresholds"])
        print_report(rows)
        if args.verify:
            if rows != artifact["benchmark"]:
                raise SystemExit("Benchmark totals differ from the checkpoint report.")
            print("All raw totals match the checkpoint report.")


if __name__ == "__main__":
    main()
