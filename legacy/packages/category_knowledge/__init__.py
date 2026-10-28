"""Open vocabulary structure priors over an immutable Gaussian scene.

Importing this package does not load a model or allocate GPU memory.
"""

from .types import (KnowledgeGraph, TargetState, RegionGraph, RelationEdge,
                    MatchResult, MembershipDecision)

__all__ = ["KnowledgeGraph", "TargetState", "RegionGraph", "RelationEdge",
           "MatchResult", "MembershipDecision"]
