Fix settings precedence across the CLI and config resolver. Defaults < file < CLI; only None means absent, so explicit false and zero must win. Nested merges preserve unspecified defaults and never mutate defaults or inputs, even after a caller mutates the result. CLI --enabled false must produce JSON false. Keep existing entry points.

Run visible checks with: python -m unittest discover -s tests -v
