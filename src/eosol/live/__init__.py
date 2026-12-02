"""Live mode: run episodes in a background thread and stream their events over SSE.

The streamed rows are exactly the rows of the episode log (schema v1), and every live
episode is also written to ``runs/live/``: live and replay show the same data.
"""
