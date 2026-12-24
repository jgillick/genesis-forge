"""
A griffe extension that leaves the ``Tags:`` line out of the API reference.

An MDP function's docstring ends with a line like ``Tags: posture, joints``, which the studio
groups and finds functions by. Griffe's Google-style parser would render it as a stray last
paragraph of the function's entry, so it's removed before the docstring is parsed. mkdocs.yml
loads it, by path from the repo root, which is where ``just docs`` runs.
"""

import re

import griffe

# Last in the docstring, after a blank line, as genesis_forge.spec.docstrings reads it
TAGS_LINE = re.compile(r"\n\s*\n\s*Tags:[^\n]*\s*$")


class DropTags(griffe.Extension):
    def on_instance(self, *, obj: griffe.Object, **kwargs) -> None:
        if obj.docstring is not None:
            obj.docstring.value = TAGS_LINE.sub("", obj.docstring.value)
