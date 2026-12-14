"""
incidents
===========

The Incident Signals of SAM (Singular Autonomous Module).

Detects, represents, prioritizes, and communicates signs of damage, strain,
instability, and increasing risk within the application. It answers three
questions, and only three:

    Is something harming SAM?
    Should this situation demand immediate attention?
    How severe is the risk to the application?

Pain is information. Pain is protective. Pain is not suffering. The Pain
System signals -- it does not decide, punish, or think on the application's behalf.

Typical usage
-------------
    from signals.incidents import PainCore, PainEvidence, PainCategory

    core = PainCore()
    core.lifecycle.initialize()
    core.lifecycle.activate()

    state = core.intake(
        PainCategory.OPERATIONAL,
        PainEvidence(source_component="actuation", description="task failed", raw_metric=0.5),
    )
"""

from .diagnostics import PainDiagnostics
from .escalation.framework import EscalationFramework
from .escalation.records import EscalationRecord
from .escalation.sinks import BrainAwarenessSink, DiagnosticsSink, EndocrineInfluenceSink, HealthSupervisorPrioritySink
from .interfaces import FutureRewardSystemContrastPort, FutureSelfModelDistressView, PainIntakePort
from .lifecycle import PainSystemLifecycle
from .models import PainAssessment, PainEvidence, PainOccurrence, PainSignal, PainState, PainStateSnapshot
from .pain_core import PainCore
from .persistence_tracker import PersistenceTracker, PersistenceVerdict
from .priority import PriorityInfluenceLayer, PriorityRecommendation
from .recovery_monitor import RecoveryMonitor
from .severity_engine import SeverityAssessmentEngine
from .signal_generator import PainSignalGenerator
from .types import EscalationTarget, ApplicationLifecycleState, PainCategory, PainStatus, Severity, UrgencyLevel

__version__ = "1.0.0"

__all__ = [
    "PainCore",
    "PainEvidence",
    "PainSignal",
    "PainAssessment",
    "PainOccurrence",
    "PainState",
    "PainStateSnapshot",
    "PainSignalGenerator",
    "SeverityAssessmentEngine",
    "PersistenceTracker",
    "PersistenceVerdict",
    "RecoveryMonitor",
    "EscalationFramework",
    "EscalationRecord",
    "BrainAwarenessSink",
    "HealthSupervisorPrioritySink",
    "EndocrineInfluenceSink",
    "DiagnosticsSink",
    "PriorityInfluenceLayer",
    "PriorityRecommendation",
    "PainDiagnostics",
    "PainSystemLifecycle",
    "PainIntakePort",
    "FutureSelfModelDistressView",
    "FutureRewardSystemContrastPort",
    "Severity",
    "PainCategory",
    "PainStatus",
    "EscalationTarget",
    "UrgencyLevel",
    "ApplicationLifecycleState",
    "__version__",
]
