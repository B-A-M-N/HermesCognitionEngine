"""CognitionEngine - main entry point for the Hermes Cognition Engine.

Phase 2 batching architecture:
- submit_event() enqueues events (non-blocking, fast return)
- Background worker drains queue in adaptive batches
- Batch size driven by EUP (saturation + volatility + instability)
- Backpressure throttles submissions when queue is full
- Degradation disables expensive features under pressure
"""

import logging
import os
import signal
import sys
import threading
import time
from typing import Any

import duckdb

from src.ingestion.event_ingestor import EventIngestor
from src.embedding.embedding_generator import EmbeddingGenerator
from src.perception.deterministic_stub import extract_features as stub_extract_features
from src.perception.llm_perceiver import LLMPerceiver
from src.perception.perception_cache import PerceptionCache
from src.perception import extract_validated_envelope
from src.perception.feature_preserving_stub import FeaturePreservingStubPerceiver
from src.routing.index_manager import IndexManager
from src.vm.state_updater import StateUpdater
from src.observability.audit_trail import AuditTrail
from src.observability.metrics_collector import MetricsCollector

# Phase 2 imports
from src.control.volatility_tracker import VolatilityTracker
from src.control.instability_monitor import InstabilityMonitor
from src.control.eup_calculator import EUPCalculator
from src.control.batch_scheduler import BatchScheduler
from src.control.event_queue import EventQueue, BackpressureLevel
from src.control.backpressure_manager import BackpressureManager
from src.control.degradation_manager import DegradationManager
from src.stabilization.oscillation_detector import OscillationDetector
from src.stabilization.theory_cooler import TheoryCooler

# Phase 3 imports
from src.lifecycle.garbage_collector import GarbageCollector

# Phase 4 imports
from src.versioning.fork import TheoryFork
from src.competition.manager import CompetitionManager
from src.mutation.strategies import MutationStrategy
from src.prediction.predictor import Predictor
from src.quality.ranking import QualityRanker
from src.meta.insights import MetaLearner
from src.meta.theory_generator import TheoryGenerator
from src.meta.theory_refiner import TheoryRefiner

from src.config import config as _cfg
from src.log_config import get_logger

logger = get_logger(__name__)


class CognitionEngine:
    def __init__(
        self,
        db_path: str | None = None,
        index_path: str | None = None,
        llm_api_key: str | None = None,
        llm_model: str | None = None,
        embedding_model: str | None = None,
        use_stub_perception: bool | None = None,
        derivation_version: int = 1,
        # Phase 2 config
        max_queue_size: int | None = None,
        cooling_multiplier: float | None = None,
        cooling_ticks: int | None = None,
        worker_poll_interval: float | None = None,
        # Perception mode selection
        perception_mode: str | None = None,
    ):
        # Resolve parameters: explicit arg > config > default
        self.db_path = db_path or _cfg.db_path
        self._index_path = index_path or _cfg.index_path
        _llm_key = llm_api_key or _cfg.llm_api_key
        _llm_model = llm_model or _cfg.llm_model or "gpt-4o-mini"
        _emb_model = embedding_model or "text-embedding-3-small"
        _use_stub = use_stub_perception if use_stub_perception is not None else _cfg.use_stub_perception
        _queue_size = max_queue_size or _cfg.worker_max_queue_size
        _cool_mult = cooling_multiplier or 2.0
        _cool_ticks = cooling_ticks or 10
        _poll_interval = worker_poll_interval or _cfg.worker_poll_interval

        self.derivation_version = derivation_version
        self._worker_poll_interval = _poll_interval

        # Ensure data directory exists
        os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)

        # Core components
        self.ingestor = EventIngestor(self.db_path, derivation_version)
        self.embedder = EmbeddingGenerator(
            api_key=_llm_key,
            model=_emb_model,
            use_stub=_use_stub,
        )

        # Perception — resolve mode (explicit arg > config env > auto from use_stub)
        self.use_stub = _use_stub
        _mode = (perception_mode or _cfg.perception_mode or "").strip().lower()
        _allowed_modes = {"", "stub", "feature_stub", "llm"}
        if _mode not in _allowed_modes:
            raise ValueError(
                f"perception_mode={_mode!r} not in "
                f"{sorted(m for m in _allowed_modes if m)} (or None for auto)"
            )
        if not _mode:
            # Auto-resolve from use_stub_perception for backward compatibility
            if _use_stub or not _llm_key:
                _mode = "stub"
            else:
                _mode = "llm"
        if _mode == "llm" and not _llm_key:
            logger.warning(
                "perception_mode=llm but no API key — falling back to stub mode"
            )
            _mode = "stub"
        self.perception_mode = _mode
        self.cache = PerceptionCache(max_size=_cfg.perception_cache_size)
        self.llm_perceiver: LLMPerceiver | None = None
        if _mode == "llm" and _llm_key:
            self.llm_perceiver = LLMPerceiver(api_key=_llm_key, model=_llm_model)
        self._feature_perceiver = FeaturePreservingStubPerceiver()

        # Routing
        self.index_manager = IndexManager(self.ingestor._conn, self._index_path)

        # Phase 2: Control components
        self.volatility_tracker = VolatilityTracker(window_size=50)
        self.instability_monitor = InstabilityMonitor(window_size=20)
        self.theory_cooler = TheoryCooler(
            cooling_multiplier=_cool_mult,
            cooling_ticks=_cool_ticks,
        )
        self.eup_calculator = EUPCalculator()
        self.batch_scheduler = BatchScheduler(self.eup_calculator)
        self.event_queue = EventQueue(max_size=_queue_size)
        self.backpressure_manager = BackpressureManager(self.event_queue)
        self.degradation_manager = DegradationManager()

        # VM + State (wired with Phase 2 monitors)
        self.updater = StateUpdater(
            self.ingestor._conn,
            derivation_version,
            instability_monitor=self.instability_monitor,
            theory_cooler=self.theory_cooler,
            tier2_index=self.index_manager.tier2,
        )

        # Observability
        self.audit = AuditTrail(self.ingestor._conn)
        self.metrics = MetricsCollector(self.ingestor._conn)

        # Phase 3: Garbage collection
        self.garbage_collector = GarbageCollector(
            self.ingestor._conn,
            on_retire=self.index_manager.mark_retired,
        )
        self._events_since_maintenance = 0
        self._maintenance_interval = _cfg.maintenance_interval

        # Phase 4: Meta-models & theory competition
        self.theory_fork = TheoryFork(self.ingestor._conn)
        self.competition_manager = CompetitionManager(self.ingestor._conn)
        self.mutation_strategy = MutationStrategy(self.ingestor._conn)
        self.predictor = Predictor(self.ingestor._conn)
        self.quality_ranker = QualityRanker(self.ingestor._conn)
        self.meta_learner = MetaLearner(self.ingestor._conn)
        self.theory_generator = TheoryGenerator(self.ingestor._conn)
        self.theory_refiner = TheoryRefiner(
            self.ingestor._conn,
            llm_perceiver=self.llm_perceiver,
        )

        # Worker thread control
        self._worker_thread: threading.Thread | None = None
        self._worker_running = False
        self._results: dict[str, dict] = {}  # event_id -> result
        self._results_lock = threading.Lock()
        self._write_lock = threading.RLock()  # DuckDB single-writer guard (RLock for nested calls)

        logger.info(
            "CognitionEngine initialized: db=%s mode=%s queue_size=%d",
            db_path, self.perception_mode, max_queue_size or _cfg.worker_max_queue_size,
        )

    # ── Public API ──────────────────────────────────────────────────────

    def submit_event(self, event: dict[str, Any]) -> bool:
        """Submit an event for asynchronous processing.

        Returns immediately. Events are queued and processed by the
        background worker in adaptive batches. Use get_result() to
        retrieve results.

        If the queue is full and backpressure is critical, the event
        may be dropped (returns False).

        Returns:
            True if the event was queued, False if dropped.
        """
        # Check backpressure — shed events under critical load
        if self.backpressure_manager.should_shed():
            logger.warning("Event dropped due to critical backpressure")
            return False

        try:
            self.event_queue.put(event, timeout=5.0)
            return True
        except Exception:
            logger.warning("Event queue full, event dropped")
            return False

    def process_event(self, event: dict[str, Any], candidate_theories: list[str] | None = None) -> dict[str, Any]:
        """Process a single event synchronously (no batching).

        This is the direct processing path — ingest, extract, route,
        compute, apply. Used by the worker for batch processing and
        for backward compatibility.

        All DuckDB writes are serialized under _write_lock.

        Args:
            event: The event dict to process.
            candidate_theories: Optional. When provided, bypasses routing
                and processes only the specified theory IDs. Used by the
                competition endpoint to avoid routing to all 20+ theories
                per round, which would waste ~200 unnecessary DB ops.

        Returns:
            Dict with event_id, features, deltas_applied, results.
        """
        # 2. Extract features OUTSIDE the write lock. In llm mode this may
        #    call the LLM (up to 30s via the circuit breaker); doing that
        #    under the lock would block all other event processing. The cache
        #    is in-memory and safe to consult concurrently.
        cached = self.cache.get(event)
        if cached:
            features = cached
        else:
            features = self._perceive(event)
            self.cache.put(event, features)

        _spawn_maintenance = False
        with self._write_lock:
            # All DuckDB writes wrapped in a single outer transaction
            self.ingestor._conn.execute("BEGIN TRANSACTION")
            try:
                # 1. Ingest
                event_id = self.ingestor.ingest(event)

                # 2b. Persist features for replayability — BEFORE any belief
                #     update. No belief update occurs without a persisted,
                #     validated feature link.
                self.ingestor.store_features(
                    event_id,
                    features,
                    source=features.get("perception_source", "unknown"),
                    version=features.get("perception_version", 1),
                )

                # 3. Track volatility
                self.volatility_tracker.add_sample(
                    features["alignment_score"], features["confidence"]
                )

                # 4. Generate embedding
                embedding = self.embedder.generate(features["semantic_implication"])
                # 4b. Store embedding in DB
                try:
                    self.ingestor.store_embedding(
                        event_id, embedding, self.embedder.model
                    )
                    if self.index_manager and self.index_manager.tier2:
                        self.index_manager.tier2.invalidate_cache()
                except Exception as e:
                    logger.warning("Failed to store embedding for event %s: %s", event_id[:8], e)

                # 5. Route (respecting degradation mode)
                degradation = self.degradation_manager.current_mode()
                if candidate_theories is not None:
                    # Caller specified exact theories — skip routing (competition path)
                    candidates = candidate_theories
                elif degradation.value in ("minimal", "survival"):
                    candidates = self.index_manager.tier1.query(action=event.get("action"))
                    if not candidates:
                        candidates = [t["theory_id"] for t in self.updater.get_all_theories()]
                else:
                    candidates = self.index_manager.route(
                        action=event.get("action"),
                        scope=event.get("scope"),
                        embedding=embedding,
                    )

                # 6+7. Compute and apply deltas
                results = []
                for theory_id in candidates:
                    result = self.updater.apply_delta(
                        event_id, theory_id, features,
                        provenance_depth=event.get("provenance_depth", 0),
                        embedding=embedding,
                    )
                    if not result.get("skipped"):
                        results.append(result)
                        self.metrics.record_delta(
                            result.get("effective_delta", 0),
                            result.get("evidence_type", "neutral"),
                        )
                        # Phase 3: feed delta back to index for self-correction
                        self.index_manager.record_delta(
                            theory_id, result.get("effective_delta", 0), cache_hit=True
                        )

                # 7b. Phase 4: Make predictions before processing, validate after
                prediction_ids = {}
                for theory_id in candidates:
                    try:
                        pred = self.predictor.make_prediction(theory_id, str(features["semantic_implication"]))
                        if pred:
                            prediction_ids[theory_id] = pred["prediction_id"]
                    except Exception as e:
                        logger.warning("Prediction failed for theory %s: %s", theory_id[:8], e)

                # 7c. Validate predictions against actual outcome
                if event.get("outcome") and prediction_ids:
                    for theory_id, pred_id in prediction_ids.items():
                        try:
                            self.predictor.validate_prediction(
                                pred_id, {"outcome": event["outcome"]}
                            )
                        except Exception as e:
                            logger.debug("Validation failed for prediction %s: %s", pred_id[:8], e)

                # 8. Check oscillation & trigger cooling
                for theory_id in candidates:
                    if self.instability_monitor.is_oscillating(theory_id):
                        self.theory_cooler.apply_cooling(theory_id)
                        logger.info("Cooling applied to oscillating theory %s", theory_id[:8])

                # 9. Update control state
                self._update_control_state()

                # Phase 3: periodic index rebalancing + garbage collection
                self._events_since_maintenance += 1
                if self._events_since_maintenance >= self._maintenance_interval:
                    self._events_since_maintenance = 0
                    _spawn_maintenance = True

                self.ingestor._conn.execute("COMMIT")

            except Exception:
                self.ingestor._conn.execute("ROLLBACK")
                raise

            result = {
                "event_id": event_id,
                "features": features,
                "candidates_found": len(candidates),
                "deltas_applied": len(results),
                "results": results,
                "degradation_mode": degradation.value,
                "backpressure": self.backpressure_manager.level().value,
                "queued": False,
            }

        # Spawn maintenance thread OUTSIDE the write lock to avoid
        # holding the lock across thread-creation overhead.
        if _spawn_maintenance:
            threading.Thread(
                target=self._run_maintenance_safe,
                daemon=True,
                name="maintenance",
            ).start()
        return result

    def _perceive(self, event: dict[str, Any]) -> dict[str, Any]:
        """Extract features based on ``self.perception_mode``.

        - ``stub``: always the deterministic stub (ignores envelopes).
        - ``feature_stub``: validated ``_hermes_perception`` envelope if
          present, else deterministic stub fallback.
        - ``llm``: validated envelope if present, else engine-side LLM
          perceiver.

        The returned dict always carries ``perception_source`` and
        ``perception_version`` for provenance persistence. This method never
        emits discrete evidence labels — the VM is the sole discretizer.
        """
        mode = self.perception_mode

        # stub mode: always deterministic, never consumes envelopes
        if mode == "stub":
            features = stub_extract_features(event)
            features.setdefault("perception_source", "deterministic_stub")
            features.setdefault("perception_version", 1)
            return features

        # feature_stub and llm: envelope-first
        validated = extract_validated_envelope(event)
        if validated is not None:
            return validated

        # Fallback: llm calls the LLM perceiver; feature_stub uses the stub
        if mode == "llm" and self.llm_perceiver is not None:
            features = self.llm_perceiver.extract_features(event)
            features.setdefault("perception_source", "engine_llm")
            features.setdefault("perception_version", 1)
            return features

        # feature_stub fallback (or llm without a perceiver)
        features = stub_extract_features(event)
        features.setdefault("perception_source", "deterministic_stub")
        features.setdefault("perception_version", 1)
        return features

    def get_stored_features(self, event_id: str) -> dict[str, Any] | None:
        """Retrieve persisted perception features for an event (replay path).

        Reads from the ``event_features`` table — never calls an LLM.
        """
        with self._write_lock:
            return self.ingestor.get_stored_features(event_id)

    def get_result(self, event_id: str, timeout: float = 30.0) -> dict | None:
        """Get the result of a previously submitted event.

        Blocks until the result is available or timeout expires.
        Removes the result from the internal cache.
        """
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self._results_lock:
                if event_id in self._results:
                    return self._results.pop(event_id)
            time.sleep(0.05)
        return None

    def peek_result(self, event_id: str) -> dict | None:
        """Check if a result is available without removing it."""
        with self._results_lock:
            return self._results.get(event_id)

    # ── Worker thread ───────────────────────────────────────────────────

    def start_worker(self) -> None:
        """Start the background batch processing worker."""
        if self._worker_running:
            return
        self._worker_running = True
        self._worker_thread = threading.Thread(
            target=self._worker_loop, daemon=True, name="cognition-worker"
        )
        self._worker_thread.start()
        logger.info("Background worker started")

    def stop_worker(self) -> None:
        """Stop the background worker."""
        self._worker_running = False
        if self._worker_thread:
            self._worker_thread.join(timeout=5.0)
            self._worker_thread = None
        logger.info("Background worker stopped")

    def _worker_loop(self) -> None:
        """Main worker loop: drain queue in adaptive batches."""
        while self._worker_running:
            try:
                # Update control state before deciding batch size
                self._update_control_state()

                # Check if we should process a batch
                if self.event_queue.is_empty():
                    time.sleep(self._worker_poll_interval)
                    continue

                # Get adaptive batch size from scheduler
                eup = self.get_eup()
                config = self.batch_scheduler.get_config(eup)
                batch_size = config.batch_size

                # Don't wait for a full batch if we have events
                batch = self.event_queue.get_batch(
                    batch_size=batch_size,
                    timeout=min(config.interval_seconds, 1.0),
                )

                if batch:
                    self._process_batch(batch)

            except Exception as e:
                logger.error("Worker error: %s", e)
                time.sleep(0.5)

    def _process_batch(self, events: list[dict]) -> None:
        """Process a batch of events through the pipeline."""
        logger.debug("Processing batch of %d events", len(events))
        for event in events:
            try:
                result = self.process_event(event)
                with self._results_lock:
                    self._results[result["event_id"]] = result
            except Exception as e:
                logger.error("Failed to process event in batch: %s", e)

    # ── Control loop ────────────────────────────────────────────────────

    def _update_control_state(self) -> None:
        """Update Phase 2 control loop: EUP → backpressure → degradation."""
        feature_variance = self.volatility_tracker.get_feature_variance()
        tracked = self.instability_monitor.tracked_theories
        if tracked:
            avg_instability = sum(
                self.instability_monitor.get_recent_delta_magnitude(t)
                for t in tracked
            ) / len(tracked)
        else:
            avg_instability = 0.0

        self.eup_calculator.calculate_eup(
            queue_depth=self.event_queue.size(),
            max_queue_size=self.event_queue.max_size,
            feature_variance=feature_variance,
            recent_delta_magnitude=avg_instability,
        )

        backpressure = self.backpressure_manager.level()
        self.degradation_manager.update(backpressure)
        self.theory_cooler.tick()

    def _run_maintenance_safe(self) -> None:
        """Background-safe wrapper for _run_maintenance. Acquires the write lock."""
        with self._write_lock:
            try:
                self._run_maintenance()
            except Exception as e:
                logger.error("Background maintenance failed: %s", e)

    def _run_maintenance(self) -> dict[str, Any]:
        """Run maintenance: Phase 3 (rebalance + GC) + Phase 4 (quality + mutations).

        NOTE: Caller MUST hold self._write_lock. Called from process_event()
        which already holds it, or from _run_maintenance_safe which acquires it.
        """
        # Phase 3: Index rebalancing + garbage collection
        rebalance = self.index_manager.rebalance()
        retired = self.garbage_collector.run_garbage_collector()
        # Re-sync retired IDs after GC so the in-memory set is never stale
        self.index_manager._sync_retired_ids()

        # Phase 5B: Autonomous theory generation from event clusters
        new_theories = []
        try:
            new_theory_ids = self.theory_generator.generate()
            for tid in new_theory_ids:
                theory = self.updater.get_theory(tid)
                if theory:
                    # Register with all standard actions so the theory is routable
                    # regardless of which event type matches its pattern
                    scope = theory.get("belief_scope", "general")
                    self.index_manager.register_theory(
                        tid,
                        scope,
                        ["user_action", "system_event", "observation"],
                    )
                    new_theories.append(tid)
        except Exception as e:
            logger.error("Theory generation failed: %s", e)

        # Phase 5C: LLM-driven theory refinement (only when LLM is available)
        refinements = []
        try:
            refinements = self.theory_refiner.refine_all()
        except Exception as e:
            logger.error("Theory refinement failed: %s", e)

        # Phase 4: Quality ranking — update prediction accuracy for all theories
        theories = self.get_theories()
        quality_scores = {}
        mutated = []
        for theory in theories:
            try:
                tid = theory["theory_id"]
                # Update rolling prediction accuracy in DB
                self._update_prediction_accuracy(tid)
                # Calculate quality score
                q = self.quality_ranker.calculate_theory_quality(tid)
                quality_scores[tid] = q

                # Auto-mutate low-quality theories or theories with no evidence
                should_mutate = (
                    q < _cfg.mutation_quality_threshold and self.mutation_strategy.should_mutate(theory)
                    or (theory.get("sample_size", 0) >= 10 and theory.get("support_log_odds", 0) == 0.0)
                )
                if should_mutate:
                    try:
                        child_id = self.mutation_strategy.mutate(tid, "scope_expansion")
                        if child_id:
                            self.index_manager.register_theory(
                                child_id, theory.get("belief_scope", "general"),
                                [theory.get("belief_scope", "general")]
                            )
                            mutated.append(child_id)
                    except Exception as e:
                        logger.error("Mutation failed for theory %s: %s", tid[:8], e)
            except Exception as e:
                logger.error("Maintenance failed for theory %s: %s", theory.get("theory_id", "unknown")[:8], e)

        result = {
            "promoted": len(rebalance.get("promoted", [])),
            "demoted": len(rebalance.get("demoted", [])),
            "pruned": len(rebalance.get("pruned", [])),
            "retired": retired,
            "mutated": len(mutated),
            "quality_scores": len(quality_scores),
            "new_theories": len(new_theories),
            "refinements": len(refinements),
        }
        logger.info("Maintenance: %s", result)

        # Persist Tier 1 index so mutations/rebalancing survive restarts.
        try:
            self.index_manager.save()
        except Exception as e:
            logger.error("Failed to persist Tier 1 index after maintenance: %s", e)

        return result

    def _update_prediction_accuracy(self, theory_id: str) -> None:
        """Update prediction_accuracy for a theory based on recent predictions."""
        try:
            row = self.ingestor._conn.execute(
                """SELECT COUNT(*) as total,
                          SUM(CASE WHEN accuracy = 1.0 THEN 1 ELSE 0 END) as correct
                   FROM predictions
                   WHERE theory_id = ? AND validated_at IS NOT NULL""",
                [theory_id]
            ).fetchone()
            if row and row[0] and row[0] > 0:
                accuracy = (row[1] or 0) / row[0]
                from datetime import datetime, timezone
                now_ts = datetime.now(timezone.utc).isoformat()
                self.ingestor._conn.execute(
                    """UPDATE working_theories
                       SET prediction_accuracy = ?,
                           prediction_count = ?,
                           last_prediction_at = ?
                       WHERE theory_id = ?""",
                    [accuracy, row[0], now_ts, theory_id]
                )
        except Exception as e:
            logger.warning("Failed to update prediction accuracy for %s: %s", theory_id[:8], e)

    # ── Query API ───────────────────────────────────────────────────────

    def get_eup(self) -> float:
        """Get current Epistemic Update Pressure."""
        feature_variance = self.volatility_tracker.get_feature_variance()
        tracked = self.instability_monitor.tracked_theories
        if tracked:
            avg_instability = sum(
                self.instability_monitor.get_recent_delta_magnitude(t)
                for t in tracked
            ) / len(tracked)
        else:
            avg_instability = 0.0
        return self.eup_calculator.calculate_eup(
            queue_depth=self.event_queue.size(),
            max_queue_size=self.event_queue.max_size,
            feature_variance=feature_variance,
            recent_delta_magnitude=avg_instability,
        )

    def get_control_status(self) -> dict[str, Any]:
        """Get full control status (Phases 2-4)."""
        with self._write_lock:
            eup = self.get_eup()
            return {
                "eup": eup,
                "eup_level": EUPCalculator.classify_eup(eup),
                "backpressure": self.backpressure_manager.status(),
                "degradation": self.degradation_manager.status(),
                "volatility": self.volatility_tracker.get_feature_variance(),
                "oscillating_theories": self.instability_monitor.tracked_theories,
                "cooled_theories": self.theory_cooler.cooled_theories,
                "batch_config": self.batch_scheduler.get_config(eup).__dict__,
                "queue_depth": self.event_queue.size(),
                "queue_max": self.event_queue.max_size,
                # Phase 3
                "index_size": self.index_manager.statistics.get_index_size(),
                "routing_efficiency": self.index_manager.statistics.get_routing_efficiency(),
                # Phase 4
                "quality_rankings_count": len(self.quality_ranker.get_rankings()),
            }

    def seed_theories(self) -> list[str]:
        """Seed initial placeholder theories."""
        with self._write_lock:
            return self.index_manager.seed_initial_theories()

    def get_theories(self) -> list[dict[str, Any]]:
        with self._write_lock:
            return self.updater.get_all_theories()

    def get_theory(self, theory_id: str) -> dict[str, Any] | None:
        with self._write_lock:
            return self.updater.get_theory(theory_id)

    def get_audit_trail(self, theory_id: str) -> dict[str, Any]:
        with self._write_lock:
            return self.audit.replay_chain(theory_id)

    def get_metrics(self) -> dict[str, Any]:
        with self._write_lock:
            return self.metrics.get_summary()

    # ── Phase 4: Meta-Model APIs ─────────────────────────────────────────

    def get_quality_rankings(self) -> list[dict[str, Any]]:
        """Get all theories ranked by quality score (highest first)."""
        with self._write_lock:
            return self.quality_ranker.get_rankings()

    def get_theory_quality(self, theory_id: str) -> float:
        """Get the quality score for a single theory (0.0-1.0)."""
        with self._write_lock:
            return self.quality_ranker.calculate_theory_quality(theory_id)

    def fork_theory(self, theory_id: str, modification: str) -> str:
        """Create a forked (modified) version of a theory. Returns new theory_id."""
        with self._write_lock:
            return self.theory_fork.fork_theory(theory_id, modification)

    def compare_theories(self, theory_id_a: str, theory_id_b: str) -> dict[str, Any]:
        """Compare two theory versions."""
        with self._write_lock:
            return self.theory_fork.compare_theories(theory_id_a, theory_id_b)

    def start_competition(self, phenomenon: str, theory_ids: list[str]) -> str:
        """Start a competition between theories for a phenomenon."""
        with self._write_lock:
            return self.competition_manager.start_competition(phenomenon, theory_ids)

    def end_competition(self, competition_id: str) -> dict[str, Any]:
        """End a competition and get results."""
        with self._write_lock:
            winner = self.competition_manager.end_competition(competition_id)
            results = self.competition_manager.get_competition_results(competition_id)
            # Phase 4: extract meta-insights from completed competition
            try:
                insights = self.meta_learner.learn_from_competitions(competition_id)
                results["insights"] = insights
                if winner:
                    template_id = self.meta_learner.create_template(winner)
                    results["template_id"] = template_id
            except Exception as e:
                logger.warning("Meta-learning failed for competition %s: %s", competition_id[:8], e)
            return results

    def mutate_theory(self, theory_id: str, mutation_type: str = "scope_expansion") -> str:
        """Apply a mutation to a theory. Returns new theory_id."""
        with self._write_lock:
            return self.mutation_strategy.mutate(theory_id, mutation_type)

    def get_meta_insights(self, phenomenon: str) -> dict[str, Any]:
        """Analyze the theory population for a phenomenon."""
        with self._write_lock:
            return self.meta_learner.analyze_theory_population(phenomenon)

    def close(self) -> None:
        """Clean up resources gracefully."""
        logger.info("Shutting down CognitionEngine...")
        self.stop_worker()
        # Flush any remaining events in queue
        remaining = self.event_queue.size()
        if remaining > 0:
            logger.warning("Discarding %d unprocessed events", remaining)
        # Persist Tier 1 index so routing state survives restart.
        try:
            self.index_manager.save()
        except Exception as e:
            logger.error("Failed to persist Tier 1 index on shutdown: %s", e)
        self.ingestor.close()
        self.embedder.close()
        if self.llm_perceiver:
            self.llm_perceiver.close()
        logger.info("CognitionEngine shutdown complete")

    def setup_signal_handlers(self) -> None:
        """Install graceful shutdown signal handlers (for production use)."""
        import signal
        def _handler(signum, frame):
            sig_name = signal.Signals(signum).name
            logger.info("Received %s, initiating graceful shutdown...", sig_name)
            self.close()
            sys.exit(0)
        signal.signal(signal.SIGTERM, _handler)
        signal.signal(signal.SIGINT, _handler)
        logger.info("Signal handlers installed (SIGTERM, SIGINT)")
