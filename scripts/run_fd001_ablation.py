"""Preflight by default; never run a real experiment without separate approval."""

from reliabilityml.ablation_runner import main


if __name__ == "__main__":
    raise SystemExit(main())
