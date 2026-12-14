"""signals: application-wide evidence aggregation and scoring.

Two independent subsystems live here because they share a structural
pattern -- take evidence reported by other components, score it, track
it over time (persistence/decay), and hand a summary to a downstream
consumer -- but serve genuinely different consumers and must not be
conflated into one undifferentiated blob:

  signals.incidents  Negative-valence risk/failure signals (damage,
                      strain, instability). Consumers: Brain (attention/
                      priority), Security, idle_cycle (recovery urgency).
                      Formerly components/incidents.

  signals.reward      Positive-valence outcome/reinforcement signals
                      (did an action succeed, how well). Consumers:
                      idle_cycle (consolidation), programming,
                      KAMS, Security.
                      Formerly components/reward.

Neither subsystem imports the other -- confirmed with a repo-wide grep
before this move. They are grouped under one package because "is this
application-wide evidence signal important enough to be its own top-level
component" was the same question for both, and the answer for both was
"no, but the logic itself is real and load-bearing" -- see
docs/ (or the pass notes) for the fuller writeup of that
inventory decision.
"""
