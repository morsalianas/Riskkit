"""Command-line interface: ``riskkit generate-data | var | backtest``."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from riskkit import backtest as bt
from riskkit.returns import (
    load_prices_csv,
    portfolio_returns,
    prices_to_returns,
    synthetic_prices,
)
from riskkit.var import historical, monte_carlo, parametric_normal


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="riskkit", description="Market risk toolkit.")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate-data", help="write a synthetic price file")
    gen.add_argument("--out", type=Path, default=Path("data/sample_prices.csv"))
    gen.add_argument("--days", type=int, default=1500)
    gen.add_argument("--assets", type=int, default=3)
    gen.add_argument("--seed", type=int, default=42)

    for name, help_text in (("var", "compute VaR and CVaR"), ("backtest", "backtest VaR")):
        cmd = sub.add_parser(name, help=help_text)
        cmd.add_argument("prices", type=Path, help="CSV with a 'date' column and one column per asset")
        cmd.add_argument("--weights", type=float, nargs="+", help="portfolio weights (sum to 1)")
        cmd.add_argument("--confidence", type=float, default=0.99)
        cmd.add_argument("--json", action="store_true", help="machine-readable output")
        if name == "var":
            cmd.add_argument("--horizon", type=int, default=1, help="horizon in days")
            cmd.add_argument("--n-sims", type=int, default=100_000)
            cmd.add_argument("--seed", type=int, default=42)
        else:
            cmd.add_argument("--method", choices=["historical", "parametric"], default="historical")
            cmd.add_argument("--window", type=int, default=250)
    return parser


def _cmd_generate(args: argparse.Namespace) -> int:
    prices = synthetic_prices(n_days=args.days, n_assets=args.assets, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    prices.round(4).to_csv(args.out)
    print(f"Wrote {len(prices)} rows x {prices.shape[1]} assets to {args.out}")
    return 0


def _cmd_var(args: argparse.Namespace) -> int:
    returns = prices_to_returns(load_prices_csv(args.prices))
    port = portfolio_returns(returns, args.weights)
    results = [
        historical(port, args.confidence, args.horizon),
        parametric_normal(port, args.confidence, args.horizon),
        monte_carlo(
            returns, args.weights, args.confidence, args.horizon, args.n_sims, args.seed
        ),
    ]
    if args.json:
        print(json.dumps([r.as_dict() for r in results], indent=2))
        return 0
    print(f"{args.confidence:.1%} VaR / CVaR over {args.horizon} day(s), {len(port)} observations")
    print(f"{'method':<14}{'VaR':>10}{'CVaR':>10}")
    for r in results:
        print(f"{r.method:<14}{r.var:>10.4%}{r.cvar:>10.4%}")
    return 0


def _cmd_backtest(args: argparse.Namespace) -> int:
    returns = prices_to_returns(load_prices_csv(args.prices))
    port = portfolio_returns(returns, args.weights)
    forecasts = bt.rolling_var(port, args.method, args.window, args.confidence)
    hits = bt.exceptions(port, forecasts)
    n_obs, n_exc = len(hits), int(hits.sum())
    kupiec_lr, kupiec_p = bt.kupiec_pof(n_obs, n_exc, args.confidence)
    ind_lr, ind_p = bt.christoffersen_independence(hits)
    last_250 = int(hits.tail(250).sum())
    report = {
        "method": args.method,
        "confidence": args.confidence,
        "observations": n_obs,
        "exceptions": n_exc,
        "expected_exceptions": round(n_obs * (1 - args.confidence), 2),
        "kupiec_lr": kupiec_lr,
        "kupiec_p_value": kupiec_p,
        "christoffersen_lr": ind_lr,
        "christoffersen_p_value": ind_p,
        "basel_zone_last_250": bt.basel_traffic_light(last_250) if args.confidence == 0.99 else None,
    }
    if args.json:
        print(json.dumps(report, indent=2))
        return 0
    print(f"Backtest of {args.method} VaR ({args.confidence:.1%}, window {args.window})")
    print(f"  observations        : {n_obs}")
    print(f"  exceptions          : {n_exc} (expected {report['expected_exceptions']})")
    print(f"  Kupiec POF          : LR={kupiec_lr:.3f}  p={kupiec_p:.4f}")
    print(f"  Christoffersen ind. : LR={ind_lr:.3f}  p={ind_p:.4f}")
    if report["basel_zone_last_250"]:
        print(f"  Basel zone (last 250): {report['basel_zone_last_250']} ({last_250} exceptions)")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {"generate-data": _cmd_generate, "var": _cmd_var, "backtest": _cmd_backtest}
    try:
        return handlers[args.command](args)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
