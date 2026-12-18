"""cilia_agent: an LLM agent that plans YOLOv8-seg training trials under a GPU-time budget.

All search methods (LLM agents, Random, TPE) share one loop (core.runner.run_search), one trainer and one
budget ledger, so fairness is enforced by construction.
"""

__version__ = "0.1.0"
