# speculative-mechatronics — make targets
#
# The Newton physics engine is pre-release and not on PyPI. Core physics
# tests need a sibling clone (../newton); everything else runs without it.

NEWTON ?= ../newton
UV_NEWTON = uv run --with "newton[sim] @ $(NEWTON)"

.PHONY: help newton-check test test-ci lint fix exp01 exp02 exp03 figures

help:
	@grep -E '^[a-z0-9-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*##' '{printf "  %-12s %s\n", $$1, $$2}'

newton-check:
	@test -d $(NEWTON) || (echo "Newton clone not found at $(NEWTON) — git clone https://github.com/newton-physics/newton.git there, or pass NEWTON=/path"; exit 1)

test: newton-check  ## full suite (needs sibling Newton clone)
	$(UV_NEWTON) python -m unittest discover -s specmech/tests -v

test-ci:  ## newton-free subset (what CI runs)
	uv run python -m unittest -v \
	  specmech.tests.test_telemetry \
	  specmech.tests.test_vla_parser \
	  specmech.tests.test_vla_subprocess \
	  specmech.tests.test_voice_fuzzy \
	  specmech.tests.test_policies \
	  specmech.tests.test_latency \
	  specmech.tests.test_costs \
	  specmech.tests.test_replay \
	  specmech.tests.test_pareto \
	  specmech.tests.test_cdpr_geometry \
	  specmech.tests.test_cdpr_tension \
	  specmech.tests.test_cdpr_sim \
	  specmech.tests.test_array_factor \
	  specmech.tests.test_compensation

lint:  ## ruff check
	uv run ruff check specmech/ experiments/

fix:  ## ruff autofix + format
	uv run ruff check --fix specmech/ experiments/
	uv run ruff format specmech/ experiments/

exp01:  ## commitment-policy replay study (layer 1)
	uv run python experiments/exp01_commitment_replay.py

exp02:  ## six-cable feed cabin tracking study (layer 2)
	uv run python experiments/exp02_cdpr_tracking.py

exp03:  ## placement-error -> array-gain compensation loop (layer 3)
	uv run python experiments/exp03_block_array.py

figures: exp01 exp02 exp03  ## regenerate all paper figures into results/
