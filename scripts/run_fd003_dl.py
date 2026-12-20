"""Read-only preflight unless separate execution approval is supplied."""
from reliabilityml.fd003_runner import main

if __name__ == "__main__":
    raise SystemExit(main())
