"""Controlled experiments: test-input generators and evaluation.

Nothing in the inference path (pipeline, separation, vision, tracking, identity, streaming) imports this
package. A generator writes the clip PHANTOM is allowed to see to ``<experiment>/input/`` and everything
that would leak the answer (clean stems, layout, source files) to ``<experiment>/references/``. Only the
evaluation step reads references, after inference has finished. tests/unit/test_experiment_isolation.py
enforces the import boundary.
"""
