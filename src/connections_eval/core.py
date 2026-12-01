"""Core game logic and metrics for Connections puzzles."""

import random
import re
import time
import yaml
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import AbstractContextManager, suppress
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from .utils.tokens import count_tokens, extract_token_usage, extract_cost_info, extract_cache_info
from .utils.logging import log_exchange, log_summary, setup_logger
from .utils.retry import get_last_backoff_sec
from .structured import build_response_format, render_json_content, json_prompt_template
from .linter import TRAP_SENTINEL, feedback_message, lint_oneshot, splice_segment, strip_thinking
import controllog as cl
from .adapters import openrouter_adapter


def _utc_now() -> datetime:
    """Current UTC time as a naive datetime.

    Naive on purpose: every timestamp this module writes is formatted as
    ``.isoformat() + "Z"``, and a tz-aware object would render a "+00:00"
    offset before that suffix.
    """
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _cl_guard() -> AbstractContextManager[None]:
    """Guard around controllog emissions.

    Telemetry is observability, never a run dependency: a failing emit must not
    take down the evaluation.
    """
    return suppress(Exception)


@dataclass
class PuzzleGroup:
    """Represents a group in a Connections puzzle."""
    name: str
    color: str
    words: List[str]


@dataclass
class Puzzle:
    """Represents a complete Connections puzzle."""
    id: int
    date: str
    difficulty: float
    words: List[str]
    groups: List[PuzzleGroup]
    canonical: bool = False
    # One-shot trap ground truth. None = puzzle not reviewed for traps
    # (trap scoring inactive); [] = reviewed, no traps ("N/A" is correct);
    # each entry is a word set of size >= 4 — any 4-word subset that isn't
    # a real group is a valid trap claim.
    trap_groups: Optional[List[List[str]]] = None

    @property
    def max_score(self) -> int:
        """One-shot score ceiling: 5 once traps are annotated (base 3 + 2 bonus),
        else 3 — an unreviewed puzzle can't have its trap claim judged."""
        return 5 if self.trap_groups is not None else 3


@dataclass
class PuzzleResult:
    """Result of running a single puzzle."""
    won: bool
    guess_count: int
    mistake_count: int
    invalid_count: int
    solved_groups: List[str]
    time_sec: float
    total_tokens: int
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    token_count_method: str = "APPROXIMATE"
    total_cached_tokens: int = 0
    total_cost: float = 0.0
    total_upstream_cost: float = 0.0
    total_backoff_sec: float = 0.0
    # One-shot mode only: extra exchanges spent asking the model to re-submit a
    # segment that failed structural linting (see ConnectionsGame.MAX_LINT_RETRIES).
    lint_retries: int = 0
    # One-shot mode only. score = base (0/1/2, perfect=3) + trap_bonus (0 or 2).
    # max_score is 5 when the puzzle has trap annotations, else 3 (0 in classic).
    score: int = 0
    groups_correct: int = 0
    trap_bonus: int = 0
    max_score: int = 0


@dataclass
class EvalStats:
    """Aggregated evaluation statistics across puzzles."""
    puzzles_attempted: int = 0
    puzzles_solved: int = 0
    total_guesses: int = 0
    correct_guesses: int = 0
    incorrect_guesses: int = 0
    invalid_responses: int = 0
    # One-shot only: re-submission exchanges caused by structural lint failures
    lint_retries: int = 0
    total_time_sec: float = 0.0
    total_tokens: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    token_count_method: str = "APPROXIMATE"
    total_cached_tokens: int = 0
    total_cost: float = 0.0
    total_upstream_cost: float = 0.0
    total_backoff_sec: float = 0.0
    # One-shot mode only: sum of per-puzzle scores and per-puzzle maxima
    total_score: int = 0
    max_score: int = 0
    total_trap_bonus: int = 0

    def accumulate(self, result: PuzzleResult) -> None:
        """Accumulate a single puzzle result into totals."""
        self.puzzles_attempted += 1
        if result.won:
            self.puzzles_solved += 1
        self.total_guesses += result.guess_count
        self.correct_guesses += len(result.solved_groups)
        self.incorrect_guesses += result.mistake_count
        self.invalid_responses += result.invalid_count
        self.lint_retries += result.lint_retries
        self.total_time_sec += result.time_sec
        self.total_tokens += result.total_tokens
        self.total_prompt_tokens += result.total_prompt_tokens
        self.total_completion_tokens += result.total_completion_tokens
        self.total_cached_tokens += result.total_cached_tokens
        self.total_cost += result.total_cost
        self.total_upstream_cost += result.total_upstream_cost
        self.total_backoff_sec += result.total_backoff_sec
        # One-shot fields always accumulate (all stay 0 in classic mode)
        self.total_score += result.score
        self.max_score += result.max_score
        self.total_trap_bonus += result.trap_bonus
        if result.token_count_method == "API":
            self.token_count_method = "API"


@dataclass
class PuzzleDifficultyResult:
    """Result of difficulty ranking for a single puzzle."""
    puzzle_id: int
    runs: int
    wins: int
    solve_rate: float
    avg_guesses: float
    avg_mistakes: float
    model: str


@dataclass
class GameState:
    """Tracks the state of a game in progress."""
    puzzle: Puzzle
    # group colors that have been solved
    solved_groups: Set[str] = field(default_factory=set)
    guess_count: int = 0
    mistake_count: int = 0
    invalid_count: int = 0
    finished: bool = False
    won: bool = False
    start_time: Optional[float] = None
    end_time: Optional[float] = None


@dataclass
class _ExchangeTotals:
    """Token, cost, cache and backoff totals across one puzzle's exchanges.

    Field names mirror PuzzleResult's, so a result is built with ``**asdict(totals)``.
    """
    total_tokens: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    token_count_method: str = "APPROXIMATE"
    total_cached_tokens: int = 0
    total_cost: float = 0.0
    total_upstream_cost: float = 0.0
    total_backoff_sec: float = 0.0


@dataclass
class _PuzzleRunContext:
    """Transport and telemetry identifiers shared by every exchange of one puzzle."""
    model_name: str
    model_id: str
    pinned_provider: Optional[str]
    task_id: str
    session_id: str
    totals: _ExchangeTotals = field(default_factory=_ExchangeTotals)


@dataclass
class _Verdict:
    """Mode-specific scoring of one exchange, produced by a verdict callback.

    result: result string recorded in the exchange log and telemetry (in classic
        mode it is also fed back to the model as the next user turn).
    guess_text: value for the exchange log's `guess` field; None keeps the
        `<guess>` block parsed out of the response.
    log_extra: extra exchange-log fields, merged in after `result`.
    telemetry_extra: extra fields for the controllog completion-event payload.
    """
    result: str
    guess_text: Optional[str] = None
    log_extra: Dict[str, Any] = field(default_factory=dict)
    telemetry_extra: Optional[Dict[str, Any]] = None


@dataclass
class _Exchange:
    """Outcome of one model exchange (see ConnectionsGame._run_exchange)."""
    ok: bool
    content: str = ""
    verdict: Optional[_Verdict] = None
    # True when the API-error path already moved the task WIP -> FAILED
    failed_state_emitted: bool = False


@dataclass
class _OneshotOutcome:
    """Game-logic outcome of a one-shot submission, filled by its verdict callback."""
    won: bool = False
    score: int = 0
    groups_correct: int = 0
    trap_bonus: int = 0
    mistake_count: int = 0
    invalid_count: int = 0
    solved_groups: List[str] = field(default_factory=list)


@dataclass
class _PromptParts:
    """A prompt template split into the pieces a puzzle's messages are built from.

    The split is the same for every puzzle, so it runs once per game and only
    placeholder substitution is left to do per puzzle.
    """
    system: str = ""
    rules: str = ""
    # Inner text of the template's <puzzle> element (carries {{WORDS}}); None
    # when the template has no puzzle section, leaving the rules as the whole
    # user message.
    words_format: Optional[str] = None


# Assistant turn replayed when a completion returned no content: providers can
# reject an empty assistant message, and the model should be told nothing came back.
_EMPTY_TURN = "[The previous response ended before producing any output.]"


def _reasoning_is_summary_only(message: Dict) -> bool:
    """True when the message's reasoning is a provider summary, not reasoning text.

    OpenRouter's `reasoning_details` types each part: `reasoning.text` is real
    reasoning, `reasoning.summary` / `reasoning.encrypted` are not. A summary-only
    message carries no answer in `reasoning`, so it must not stand in for content.
    """
    details = message.get("reasoning_details") or []
    types = {d.get("type") for d in details if isinstance(d, dict)}
    return "reasoning.summary" in types and "reasoning.text" not in types


def _empty_response_note(response: Dict) -> str:
    """Log text for a completion that returned no content, saying why."""
    choice = response["choices"][0]
    finish = choice.get("finish_reason")
    native = choice.get("native_finish_reason")
    tokens = (response.get("usage") or {}).get("completion_tokens")
    reason = f"finish_reason={finish}" + (f" ({native})" if native and native != finish else "")
    note = f"[No content returned: {reason}"
    if tokens is not None:
        note += f", {tokens:,} completion tokens"
    if finish == "length":
        note += "; reasoning hit the output token limit before an answer was written"
    note += "]"
    summary = (choice.get("message") or {}).get("reasoning")
    if summary and _reasoning_is_summary_only(choice.get("message") or {}):
        note += f"\n\nReasoning summary: {summary.strip()}"
    return note


def _split_prompt_template(template: str) -> _PromptParts:
    """Split a prompt template on its <system>, <user> and <puzzle> tags.

    A missing section yields an empty part rather than raising, so a game can be
    constructed with a stub template.
    """
    if '<user>' not in template:
        return _PromptParts()

    system = (template.split('<user>')[0]
              .replace('<system>', '').replace('</system>', '').strip())
    user_section = template.split('<user>')[1]
    rules = user_section.split('</user>')[0].strip()
    puzzle_section = (user_section.split('</user>')[1].strip()
                      if '</user>' in user_section else '')

    words_format = None
    if puzzle_section and '<puzzle>' in puzzle_section and '</puzzle>' in puzzle_section:
        words_format = puzzle_section.split('<puzzle>')[1].split('</puzzle>')[0].strip()
    return _PromptParts(system=system, rules=rules, words_format=words_format)


def _fill_placeholders(text: str, puzzle_id: int, difficulty: float, words: List[str]) -> str:
    """Substitute the {{WORDS}}/{{PUZZLE_ID}}/{{DIFFICULTY}} placeholders."""
    return (text
            .replace("{{WORDS}}", ", ".join(words))
            .replace("{{PUZZLE_ID}}", str(puzzle_id))
            .replace("{{DIFFICULTY}}", str(difficulty)))


class ConnectionsGame:
    """Main game engine for Connections puzzles."""

    # Version for tracking evaluation framework changes
    VERSION = "4.0.0"  # One-shot mode becomes the primary eval (single submission, base 0/1/2/3 + 2-pt trap bonus)

    # Model configuration loaded from YAML file
    MODEL_CONFIG = {}

    MAX_GUESSES = 6
    MAX_MISTAKES = 4
    MAX_INVALID = 3
    # One-shot only: how many times a structurally broken response may be sent
    # back to the model for re-submission of the offending segment before it is
    # scored as-is (and so counted ONESHOT_INVALID). Classic mode keeps using
    # MAX_INVALID — there, an invalid turn is already a counted, costed event.
    MAX_LINT_RETRIES = 2
    # A repair needs the puzzle and the failed rule, not the entire previous
    # generation. Keep only a small candidate excerpt in the next turn.
    REPAIR_CONTEXT_MAX_CHARS = 2000

    def __init__(self, inputs_path: Path, log_path: Path, seed: Optional[int] = None, verbose: bool = False,
                 mode: str = "classic", reasoning_effort: Optional[str] = None,
                 structured_output: bool = False, no_thinking_block: bool = False):
        """
        Initialize the game engine.

        Args:
            inputs_path: Path to inputs directory
            log_path: Path to logs directory
            seed: Random seed for reproducibility
            verbose: Whether to print logs to console
            mode: Evaluation mode, "classic" (multi-turn) or "oneshot" (single submission)
            reasoning_effort: Reasoning effort for thinking models (e.g. 'minimal',
                'low', 'medium', 'high'); adapter defaults to 'minimal' when unset.
                Ignored for non-thinking models.
            structured_output: Opt-in JSON mode. Loads the `_json` prompt template
                variant and sends a `response_format` JSON schema so the provider
                constrains the model's output; responses are normalized back to the
                usual text protocol in _extract_content. Changes the response
                protocol, so results are not comparable with XML-format runs.
            no_thinking_block: Drop the <thinking> section from the prompt's
                RESPONSE FORMAT. Anthropic's classifier refuses prompts that ask
                the model to write its reasoning into a tag (Opus 5 on the
                Anthropic route, Opus 5.5 everywhere), so those runs need this.
        """
        self.inputs_path = inputs_path
        self.log_path = log_path
        self.seed = seed or int(time.time())
        self.verbose = verbose
        self.mode = mode
        self.reasoning_effort = reasoning_effort
        self.structured_output = structured_output
        self.no_thinking_block = no_thinking_block
        # Built once per game: the schema depends only on the mode.
        self.response_format = build_response_format(mode) if structured_output else None
        self.rng = random.Random(self.seed)

        self.puzzles = self._load_puzzles()
        self.prompt_template = self._load_prompt_template()
        # Split once here, so building a puzzle's messages is substitute-and-join.
        self.prompt_parts = _split_prompt_template(self.prompt_template)
        # OpenRouter IDs of the models that reason; filled by _load_model_mappings.
        self.thinking_models: Set[str] = set()
        self.MODEL_CONFIG = self._load_model_mappings()

        # Will be set when starting a run
        self.logger = None
        self.run_id = None

    def _load_puzzles(self) -> List[Puzzle]:
        """Load puzzles from YAML file."""
        puzzles_file = self.inputs_path / "connections_puzzles.yml"
        with open(puzzles_file, 'r') as f:
            data = yaml.safe_load(f)

        puzzles = []
        for puzzle_data in data["puzzles"]:
            groups = [
                PuzzleGroup(
                    name=group["name"],
                    color=group["color"],
                    words=group["words"]
                )
                for group in puzzle_data["groups"]
            ]

            puzzle = Puzzle(
                id=puzzle_data["id"],
                date=puzzle_data["date"],
                difficulty=puzzle_data["difficulty"],
                words=puzzle_data["words"],
                groups=groups,
                canonical=puzzle_data.get("canonical", False),
                trap_groups=puzzle_data.get("valid_trap_groups"),
            )
            puzzles.append(puzzle)

        return puzzles

    def _load_prompt_template(self) -> str:
        """Load prompt template from XML file (default filename depends on mode).

        Structured output swaps in a JSON RESPONSE FORMAT section, before
        __init__ splits the result into _PromptParts.
        """
        filename = "prompt_template_oneshot.xml" if self.mode == "oneshot" else "prompt_template.xml"
        with open(self.inputs_path / filename, 'r') as f:
            template = f.read()
        if self.no_thinking_block:
            template = self._strip_thinking_block(template)
        return json_prompt_template(template, self.mode) if self.structured_output else template

    _THINKING_BLOCK_RE = re.compile(r"<thinking>\n\[Your reasoning\]\n</thinking>\n\n")

    @classmethod
    def _strip_thinking_block(cls, template: str) -> str:
        """Remove the <thinking> section from the RESPONSE FORMAT. Raises if the
        template no longer contains it, so a template edit can't silently turn
        the flag into a no-op."""
        stripped, n = cls._THINKING_BLOCK_RE.subn("", template)
        if n != 1:
            raise ValueError("no_thinking_block: prompt template has no <thinking> section to remove")
        return stripped

    @staticmethod
    def load_no_thinking_block_models(inputs_path: Path) -> Set[str]:
        """CLI model names listed under `no_thinking_block` in model_mappings.yml."""
        with open(inputs_path / "model_mappings.yml", 'r') as f:
            data = yaml.safe_load(f)
        return set(data.get("no_thinking_block") or [])

    def _load_model_mappings(self) -> Dict[str, str]:
        """Load model mappings from YAML file.

        Also records the thinking models' OpenRouter IDs on the game, so the
        adapter is told per call whether a request is a thinking request rather
        than re-reading this file to decide for itself.
        """
        mappings_file = self.inputs_path / "model_mappings.yml"
        try:
            with open(mappings_file, 'r') as f:
                data = yaml.safe_load(f)

            # Flatten the nested structure (thinking + non_thinking)
            models = {}
            models.update(data["models"]["thinking"])
            models.update(data["models"]["non_thinking"])
            self.thinking_models = set(data["models"]["thinking"].values())
            return models
        except (FileNotFoundError, KeyError, yaml.YAMLError) as e:
            raise FileNotFoundError(f"Could not load model mappings from {mappings_file}: {e}")

    def get_canonical_puzzle_ids(self) -> List[int]:
        """Return IDs of puzzles marked canonical."""
        return [p.id for p in self.puzzles if p.canonical]

    def _build_initial_messages(self, puzzle: Puzzle, rng: random.Random) -> List[Dict]:
        """Build the initial system and user messages for a puzzle."""
        shuffled_words = puzzle.words.copy()
        rng.shuffle(shuffled_words)

        parts = self.prompt_parts
        user_content = parts.rules
        if parts.words_format is not None:
            words_content = _fill_placeholders(
                parts.words_format, puzzle.id, puzzle.difficulty, shuffled_words
            ).strip()
            user_content += f"\n\nAvailable words: {words_content}"

        return [
            {"role": "system", "content": parts.system},
            {"role": "user", "content": user_content},
        ]

    def _emit_model_telemetry(self, ctx: _PuzzleRunContext, exchange: Dict[str, Any],
                              extra_payload: Optional[Dict] = None) -> None:
        """Emit controllog prompt and completion events for one logged exchange.

        Reads the request, response, token counts, timings and result straight
        off the exchange-log record, so telemetry cannot drift from the log.

        extra_payload, when given, is merged into the completion event payload
        (used by one-shot mode to attach score/groups_correct without changing
        classic call sites).
        """
        puzzle_id = exchange["puzzle_id"]
        guess_index = exchange["guess_index"]
        backoff_ms = exchange["backoff_ms"]
        with _cl_guard():
            exchange_id = cl.new_id()
            cl.model_prompt(
                task_id=ctx.task_id,
                agent_id="agent:connections_eval",
                run_id=self.run_id,
                project_id="connections_eval",
                provider="openrouter",
                model=ctx.model_id,
                prompt_tokens=exchange["prompt_tokens"] or 0,
                request_text=exchange["request"],
                payload={"puzzle_id": puzzle_id, "guess_index": guess_index},
                exchange_id=exchange_id,
            )
            cl.model_completion(
                task_id=ctx.task_id,
                agent_id="agent:connections_eval",
                run_id=self.run_id,
                project_id="connections_eval",
                provider="openrouter",
                model=ctx.model_id,
                completion_tokens=exchange["completion_tokens"] or 0,
                wall_ms=exchange["latency_ms"],
                response_text=exchange["response"],
                cost_money=exchange.get("cost"),
                upstream_cost_money=exchange.get("upstream_cost"),
                payload={
                    "puzzle_id": puzzle_id,
                    "guess_index": guess_index,
                    "result": exchange["result"],
                    **(extra_payload or {}),
                },
                exchange_id=exchange_id,
            )
            # Separate posting for time spent in retry backoff (upstream 429s, etc.),
            # so reporting can split inference-time from queue-wait-time.
            if backoff_ms > 0:
                cl.event(
                    kind="model_backoff",
                    actor={"agent_id": "agent:connections_eval", "task_id": ctx.task_id},
                    run_id=self.run_id,
                    payload={
                        "puzzle_id": puzzle_id,
                        "guess_index": guess_index,
                        "model": ctx.model_id,
                        "backoff_ms": backoff_ms,
                    },
                    postings=[
                        cl.post("resource.time_ms", "agent:agent:connections_eval", "ms", -int(backoff_ms), {"kind": "backoff"}),
                        cl.post("resource.time_ms", "project:connections_eval", "ms", +int(backoff_ms), {"kind": "backoff"}),
                    ],
                    project_id="connections_eval",
                    source="runtime",
                )

    def run_evaluation(
        self,
        model_name: str,
        max_puzzles: Optional[int] = None,
        is_interactive: bool = False,
        threads: int = 1,
        puzzle_ids: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        """
        Run evaluation on puzzles.

        The mode is fixed at construction time (the prompt template is loaded
        from it), so a run always evaluates in self.mode.

        Args:
            model_name: Name of model to evaluate (or label for interactive)
            max_puzzles: Maximum number of puzzles to run
            is_interactive: Whether to run in interactive mode
            threads: Number of parallel threads (forced to 1 for interactive)
            puzzle_ids: Specific puzzle IDs to run (preserves order; mutually exclusive with max_puzzles)

        Returns:
            Summary statistics dict
        """
        mode = self.mode
        is_oneshot = mode == "oneshot"

        # Interactive mode is inherently single-threaded (requires stdin)
        if is_interactive:
            threads = 1

        start_timestamp = _utc_now().isoformat() + "Z"
        self.run_id = f"{_utc_now().strftime('%Y-%m-%dT%H-%M-%S')}_{model_name}"
        self.logger = setup_logger(self.log_path, self.run_id, verbose=self.verbose)
        with _cl_guard():
            cl.init(project_id="connections_eval", log_dir=self.log_path)

        # Build puzzle list
        if puzzle_ids is not None:
            puzzle_map = {p.id: p for p in self.puzzles}
            puzzles_to_run = [puzzle_map[pid] for pid in puzzle_ids if pid in puzzle_map]
            missing = set(puzzle_ids) - set(puzzle_map.keys())
            if missing:
                self.logger.warning(f"Puzzle IDs not found: {sorted(missing)}")
        else:
            puzzles_to_run = self.puzzles.copy()
            self.rng.shuffle(puzzles_to_run)
            if max_puzzles:
                puzzles_to_run = puzzles_to_run[:max_puzzles]

        stats = EvalStats()

        if threads <= 1:
            # Sequential: stop on first error so the user can investigate
            for puzzle in puzzles_to_run:
                try:
                    if is_interactive:
                        result = (self._run_puzzle_oneshot_interactive(puzzle) if is_oneshot
                                  else self._run_puzzle_interactive(puzzle))
                    else:
                        result = (self._run_puzzle_oneshot_ai(puzzle, model_name, self.rng) if is_oneshot
                                  else self._run_puzzle_ai(puzzle, model_name, self.rng))
                    stats.accumulate(result)
                except Exception as e:
                    if getattr(e, "non_retryable", False):
                        # e.g. insufficient credits — abort the run, no summary
                        raise
                    self.logger.error(f"Error running puzzle {puzzle.id}: {e}")
                    break
        else:
            # Parallel: jobs already submitted, skip failures and continue
            def _run_one(p: Puzzle) -> Tuple[int, Optional[PuzzleResult], Optional[Exception]]:
                thread_rng = random.Random(self.seed + p.id)
                try:
                    run = self._run_puzzle_oneshot_ai if is_oneshot else self._run_puzzle_ai
                    return (p.id, run(p, model_name, thread_rng), None)
                except Exception as e:
                    return (p.id, None, e)

            results: List[Tuple[int, Optional[PuzzleResult], Optional[Exception]]] = []
            abort_exc: Optional[Exception] = None
            with ThreadPoolExecutor(max_workers=threads) as executor:
                futures = {executor.submit(_run_one, p): p for p in puzzles_to_run}
                for future in as_completed(futures):
                    pid, result, exc = future.result()
                    if exc is not None and getattr(exc, "non_retryable", False):
                        # e.g. insufficient credits — cancel every queued puzzle
                        # so remaining API calls never start (in-flight threads
                        # finish their current call), then abort with no summary.
                        abort_exc = exc
                        executor.shutdown(wait=False, cancel_futures=True)
                        break
                    results.append((pid, result, exc))
            if abort_exc is not None:
                raise abort_exc

            for puzzle_id, result, exc in results:
                if exc is not None:
                    self.logger.error(f"Error running puzzle {puzzle_id}: {exc}")
                    continue
                stats.accumulate(result)

        # Build summary
        end_timestamp = _utc_now().isoformat() + "Z"
        total_inference_sec = max(0.0, stats.total_time_sec - stats.total_backoff_sec)
        avg_time = (stats.total_time_sec / stats.puzzles_attempted
                    if stats.puzzles_attempted > 0 else 0.0)
        avg_inference = (total_inference_sec / stats.puzzles_attempted
                         if stats.puzzles_attempted > 0 else 0.0)

        summary = {
            "run_id": self.run_id,
            "model": model_name,
            "version": self.VERSION,
            "seed": self.seed,
            "threads": threads,
            "mode": mode,
            "reasoning_effort": self.reasoning_effort,
            "structured_output": self.structured_output,
            "no_thinking_block": self.no_thinking_block,
            "avg_time_sec": round(avg_time, 1),
            "avg_inference_sec": round(avg_inference, 1),
            "total_inference_sec": round(total_inference_sec, 3),
            "start_timestamp": start_timestamp,
            "end_timestamp": end_timestamp,
            **asdict(stats),
        }

        if is_oneshot:
            # total_score / max_score already arrive via **asdict(stats); max_score
            # accumulates the per-puzzle ceiling (5 with trap annotations, 3 without).
            summary["avg_score"] = (round(stats.total_score / stats.puzzles_attempted, 2)
                                    if stats.puzzles_attempted > 0 else 0.0)

        if puzzle_ids is not None:
            summary["puzzle_ids"] = puzzle_ids

        log_summary(self.logger, summary)
        return summary

    def _puzzle_context(self, puzzle: Puzzle, model_name: str,
                        attempt: Optional[int]) -> _PuzzleRunContext:
        """Resolve a puzzle's transport and telemetry identifiers.

        attempt: optional trial index. The normal eval path runs each puzzle once
            per run_id, so task_id is already unique. Ranking re-runs the same
            puzzle under one run_id, so callers pass the trial index to keep each
            attempt's sticky-routing session_id distinct — otherwise repeated
            trials would share a routing session and lose independence.
        """
        model_id = self.MODEL_CONFIG[model_name]
        task_id = f"T{puzzle.id}:{self.run_id}"
        return _PuzzleRunContext(
            model_name=model_name,
            model_id=model_id,
            pinned_provider=openrouter_adapter.extract_provider_slug(model_id),
            task_id=task_id,
            # Sticky-routing key shared by every turn of this puzzle.
            session_id=task_id if attempt is None else f"{task_id}:a{attempt}",
        )

    def _emit_puzzle_start(self, puzzle: Puzzle, ctx: _PuzzleRunContext) -> None:
        """Emit the NEW -> WIP transition for a puzzle.

        Called only once the prompt is built and the clock is running, so a
        failure building the prompt can't leave a task stranded in WIP.
        """
        with _cl_guard():
            cl.state_move(
                task_id=ctx.task_id, from_="NEW", to="WIP",
                project_id="connections_eval",
                agent_id="agent:connections_eval",
                run_id=self.run_id,
                payload={"puzzle_id": puzzle.id},
            )

    def _emit_puzzle_finish(self, puzzle: Puzzle, ctx: _PuzzleRunContext, won: bool) -> None:
        """Emit the final WIP -> DONE/FAILED transition for a puzzle."""
        with _cl_guard():
            cl.state_move(
                task_id=ctx.task_id, from_="WIP", to=("DONE" if won else "FAILED"),
                project_id="connections_eval",
                agent_id="agent:connections_eval",
                run_id=self.run_id,
                payload={"puzzle_id": puzzle.id},
            )

    def _chat_response_format_kwargs(self) -> Dict[str, Any]:
        """Extra chat() kwargs for structured output — empty unless opted in.

        Kept as a splat so a default run's request is byte-for-byte what it was
        before structured output existed (no `response_format` kwarg at all).
        """
        return {"response_format": self.response_format} if self.response_format else {}

    def _compact_repair_context(self, content: str) -> str:
        """Keep only useful candidate text when asking for a structural repair.

        Thinking is not needed to repair delimiters or commas. Removing it also
        handles the common truncated ``<thinking>`` response by returning a
        short marker instead of replaying thousands of tokens into the prompt.
        """
        candidate = strip_thinking(content).strip()
        if not candidate:
            return "[The previous response had no usable non-thinking content.]"
        if len(candidate) > self.REPAIR_CONTEXT_MAX_CHARS:
            candidate = "[truncated previous candidate]\n" + candidate[-self.REPAIR_CONTEXT_MAX_CHARS:]
        return "[Previous candidate excerpt for structural repair; do not add reasoning.]\n" + candidate

    def _extract_content(self, response: Dict) -> str:
        """Extract the assistant text from a response, with reasoning fallbacks.

        Under structured output the model returns JSON; it is rendered here into
        the same text protocol every parser, linter and log downstream expects,
        so nothing past this boundary knows the difference.
        """
        choice = response["choices"][0]
        message = choice["message"]
        content = message.get("content", "")
        finish_reason = choice.get("finish_reason", "unknown")

        # Handle empty content (thinking models may put output in reasoning fields)
        if not content or content.strip() == "":
            self.logger.warning(f"Empty content field. finish_reason: {finish_reason}")
            self.logger.warning(f"Message keys: {list(message.keys())}")
            self.logger.warning(f"Full message: {message}")
            self.logger.warning(f"Full choice: {choice}")

            if finish_reason == "length":
                self.logger.error("Response truncated due to token limit!")

            if _reasoning_is_summary_only(message):
                # e.g. amazon/ergo-1.0 on Bedrock: `reasoning` holds only a
                # "**Heading**<!-- -->" summary of the hidden (encrypted)
                # reasoning, never the answer. Using it as content made a
                # truncated completion look like a malformed response.
                self.logger.info("Reasoning is a summary only; leaving content empty")
            elif "reasoning" in message:
                self.logger.info("Found reasoning field, using it as content")
                content = message["reasoning"]
            elif "extended_thinking" in message:
                self.logger.info("Found extended_thinking field, using it as content")
                content = message["extended_thinking"]

        content = content.strip() if content else ""
        if content and self.structured_output:
            content = render_json_content(content, self.mode)
        return content

    def _accumulate_token_usage(
        self, response: Dict, messages: List[Dict], content: str,
        totals: _ExchangeTotals
    ) -> Tuple[Optional[int], Optional[int]]:
        """Add this exchange's token usage to totals.

        Returns the API-reported (prompt, completion) counts, which are None when
        the response carried no usage block — the totals then take approximate
        counts, but the logged numbers stay honest about being absent.
        """
        prompt_tokens, completion_tokens, method = extract_token_usage(response)
        if prompt_tokens and completion_tokens:
            totals.total_prompt_tokens += prompt_tokens
            totals.total_completion_tokens += completion_tokens
            totals.total_tokens += prompt_tokens + completion_tokens
            totals.token_count_method = method
        else:
            prompt_text = " ".join([msg["content"] for msg in messages])
            approx_prompt = count_tokens(prompt_text)
            approx_completion = count_tokens(content)
            totals.total_prompt_tokens += approx_prompt
            totals.total_completion_tokens += approx_completion
            totals.total_tokens += approx_prompt + approx_completion
        return prompt_tokens, completion_tokens

    def _run_exchange(
        self,
        ctx: _PuzzleRunContext,
        puzzle: Puzzle,
        messages: List[Dict],
        verdict_fn: Callable[[str, Dict[str, str]], _Verdict],
        guess_index_fn: Callable[[], int],
        error_payload_extra: Optional[Dict[str, Any]] = None,
    ) -> _Exchange:
        """Run one model exchange: transport, accounting, scoring, telemetry.

        Calls the model, accumulates tokens/cost/cache/backoff into ctx.totals,
        hands the response to verdict_fn for mode-specific scoring, then logs the
        exchange and emits controllog telemetry. The API-error path lives here
        too: it logs an API_ERROR exchange, emits `model_response_error` plus the
        WIP -> FAILED state move, and returns _Exchange(ok=False). Non-retryable
        errors (e.g. insufficient credits) propagate to the caller instead.

        verdict_fn runs inside the same try as the API call, so a scoring failure
        is reported the same way a transport failure is.

        guess_index_fn is a callback rather than a value because classic mode
        logs the guess index *after* the verdict has incremented it.

        error_payload_extra adds fields to the `model_response_error` payload.
        """
        start = time.time()
        try:
            # Pin to provider on all calls to enable prompt caching
            # (requires provider + cache_control + prefix >= 1024 tokens).
            # session_id keeps every turn of this puzzle on one upstream
            # provider (sticky routing) so caching also works for cloaked /
            # non-pinnable models that have no provider slug.
            response = openrouter_adapter.chat(
                messages, ctx.model_id, provider=ctx.pinned_provider,
                session_id=ctx.session_id, reasoning_effort=self.reasoning_effort,
                thinking=ctx.model_id in self.thinking_models,
                **self._chat_response_format_kwargs(),
            )

            backoff_sec = float(response.pop("_backoff_sec", 0.0))
            ctx.totals.total_backoff_sec += backoff_sec

            content = self._extract_content(response)
            structured_response = self._parse_structured_response(content)

            prompt_tokens, completion_tokens = self._accumulate_token_usage(
                response, messages, content, ctx.totals
            )

            cost, upstream_cost = extract_cost_info(response)
            if cost is not None:
                ctx.totals.total_cost += cost
            if upstream_cost is not None:
                ctx.totals.total_upstream_cost += upstream_cost

            cache_info = extract_cache_info(response)
            if cache_info.get("cached_tokens"):
                ctx.totals.total_cached_tokens += cache_info["cached_tokens"]

            verdict = verdict_fn(content, structured_response)

        except Exception as e:
            if getattr(e, "non_retryable", False):
                raise
            elapsed_ms = int((time.time() - start) * 1000)
            backoff_sec = get_last_backoff_sec()
            ctx.totals.total_backoff_sec += backoff_sec
            backoff_ms = int(backoff_sec * 1000)
            inference_ms = max(0, elapsed_ms - backoff_ms)
            guess_index = guess_index_fn()

            log_exchange(self.logger, {
                "run_id": self.run_id,
                "model": ctx.model_name,
                "puzzle_id": puzzle.id,
                "guess_index": guess_index,
                "request": messages[-1]["content"],
                "response": str(e),
                "latency_ms": elapsed_ms,
                "backoff_ms": backoff_ms,
                "inference_ms": inference_ms,
                "prompt_tokens": None,
                "completion_tokens": None,
                "result": "API_ERROR",
                "error_type": type(e).__name__,
            })

            self.logger.error(f"API call failed: {str(e)}")
            failed_state_emitted = False
            with _cl_guard():
                # Diagnostic event: stash error text in response_text and elapsed in wall_ms
                # because the events.payload_json STRUCT schema has no `error`/`latency_ms` fields,
                # and unknown fields are silently dropped at ingest.
                cl.event(
                    kind="model_response_error",
                    actor={"agent_id": "agent:connections_eval", "task_id": ctx.task_id},
                    run_id=self.run_id,
                    payload={
                        "model": ctx.model_name,
                        "puzzle_id": puzzle.id,
                        "guess_index": guess_index,
                        "phase": "error",
                        "wall_ms": elapsed_ms,
                        "response_text": str(e),
                        **(error_payload_extra or {}),
                    },
                    project_id="connections_eval",
                    source="runtime",
                )
                # Canonical state transition — must be a state_move event so the
                # renderer (and any other state_move consumer) sees WIP → FAILED.
                cl.state_move(
                    task_id=ctx.task_id, from_="WIP", to="FAILED",
                    project_id="connections_eval",
                    agent_id="agent:connections_eval",
                    run_id=self.run_id,
                    payload={"puzzle_id": puzzle.id, "reason": "api_error"},
                )
                # Only once BOTH emits land: a half-emitted failure still
                # needs the normal final state move from the caller.
                failed_state_emitted = True

            return _Exchange(ok=False, failed_state_emitted=failed_state_emitted)

        elapsed_ms = int((time.time() - start) * 1000)
        backoff_ms = int(backoff_sec * 1000)
        inference_ms = max(0, elapsed_ms - backoff_ms)
        guess_index = guess_index_fn()
        exchange_data = {
            "run_id": self.run_id,
            "model": ctx.model_name,
            "puzzle_id": puzzle.id,
            "guess_index": guess_index,
            "request": messages[-1]["content"],
            # Logged (and shown in the log viewer) text only: an empty
            # completion says why it is empty instead of rendering blank.
            "response": content or _empty_response_note(response),
            "thinking": structured_response.get('thinking', ''),
            "guess": (structured_response.get('guess', '') if verdict.guess_text is None
                      else verdict.guess_text),
            "confidence": structured_response.get('confidence', ''),
            "latency_ms": elapsed_ms,
            "backoff_ms": backoff_ms,
            "inference_ms": inference_ms,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "result": verdict.result,
            **verdict.log_extra,
        }

        if cost is not None:
            exchange_data["cost"] = cost
        if upstream_cost is not None:
            exchange_data["upstream_cost"] = upstream_cost
        if cache_info.get("cached_tokens") is not None:
            exchange_data["cached_tokens"] = cache_info["cached_tokens"]
        if cache_info.get("cache_discount") is not None:
            exchange_data["cache_discount"] = cache_info["cache_discount"]

        # Response metadata for distinguishing transient provider faults (e.g.
        # zero-usage partial responses, see PartialResponseError) from real
        # model answers when triaging INVALID results after the fact.
        exchange_data["finish_reason"] = response["choices"][0].get("finish_reason")
        exchange_data["native_finish_reason"] = response["choices"][0].get("native_finish_reason")
        exchange_data["provider"] = response.get("provider")
        exchange_data["usage"] = response.get("usage")

        log_exchange(self.logger, exchange_data)

        self._emit_model_telemetry(ctx, exchange_data, verdict.telemetry_extra)

        return _Exchange(ok=True, content=content, verdict=verdict)

    def _run_puzzle_ai(self, puzzle: Puzzle, model_name: str, rng: random.Random,
                       attempt: Optional[int] = None) -> PuzzleResult:
        """Run a single puzzle with AI model (classic multi-turn mode).

        Guesses one group at a time, feeding each result back to the model until
        it solves the puzzle or exhausts its mistakes/invalid responses.
        See _puzzle_context for the `attempt` semantics.
        """
        ctx = self._puzzle_context(puzzle, model_name, attempt)

        state = GameState(puzzle=puzzle)

        messages = self._build_initial_messages(puzzle, rng)
        final_state_emitted = False

        state.start_time = time.time()
        self._emit_puzzle_start(puzzle, ctx)

        while not state.finished:
            exchange = self._run_exchange(
                ctx, puzzle, messages,
                verdict_fn=lambda content, structured: _Verdict(
                    result=self._process_guess(state, content)
                ),
                guess_index_fn=lambda: state.guess_count,
            )

            if not exchange.ok:
                final_state_emitted = exchange.failed_state_emitted
                state.finished = True
                break

            # Append response and result to conversation
            messages.append({"role": "assistant", "content": exchange.content or _EMPTY_TURN})
            if not state.finished:
                messages.append({"role": "user", "content": exchange.verdict.result})

        state.end_time = time.time()
        time_sec = state.end_time - state.start_time

        if not final_state_emitted:
            self._emit_puzzle_finish(puzzle, ctx, won=state.won)

        return PuzzleResult(
            won=state.won,
            guess_count=state.guess_count,
            mistake_count=state.mistake_count,
            invalid_count=state.invalid_count,
            solved_groups=list(state.solved_groups),
            time_sec=time_sec,
            **asdict(ctx.totals),
        )

    def _show_interactive_prompt(self, puzzle: Puzzle, instructions: List[str]) -> str:
        """Print the prompt an AI model would receive, then the mode's instructions.

        Shuffles with self.rng as the AI path does, so an interactive player sees
        the grid a model would. Returns the rendered prompt.
        """
        shuffled_words = puzzle.words.copy()
        self.rng.shuffle(shuffled_words)
        first_prompt = self._render_prompt_template(
            puzzle.id, puzzle.difficulty, shuffled_words
        )

        print(f"\n{'='*60}")
        print("PROMPT (same as AI models receive):")
        print('='*60)
        print(first_prompt)
        print('='*60)
        for line in instructions:
            print(line)
        return first_prompt

    def _print_solution(self, puzzle: Puzzle) -> None:
        """Print the puzzle's groups once an interactive game is over."""
        print("\nSolution:")
        for group in puzzle.groups:
            print(f"  {group.color.upper()}: {group.name} - {', '.join(group.words)}")

    def _run_puzzle_interactive(self, puzzle: Puzzle) -> PuzzleResult:
        """Run a single puzzle in interactive mode."""
        state = GameState(puzzle=puzzle)

        self._show_interactive_prompt(puzzle, [
            "\nYou are now playing as the AI model. Respond exactly as instructed above.",
            "Enter 4 words separated by commas, or 'quit' to exit.\n",
        ])

        state.start_time = time.time()

        while not state.finished:
            prompt = f"Guess {state.guess_count + 1}/6 (Mistakes: {state.mistake_count}/4): "
            try:
                user_input = input(prompt).strip()
                if user_input.lower() == 'quit':
                    state.finished = True
                    break

                result = self._process_guess(state, user_input)
                print(f"Result: {result}")

                if result == "CORRECT":
                    print("Congratulations! You won!")
                elif result == "CORRECT. NEXT GUESS?":
                    remaining_groups = 4 - len(state.solved_groups)
                    print(f"Great! {remaining_groups} groups remaining.")
                elif result.startswith("INCORRECT"):
                    print("Not quite.")
                elif result.startswith("INVALID_RESPONSE"):
                    print("Please try again with a valid guess.")

            except KeyboardInterrupt:
                print("\nQuitting...")
                state.finished = True
                break

        state.end_time = time.time()
        time_sec = state.end_time - state.start_time

        if state.won:
            print(f"\nCongratulations! You solved the puzzle in {state.guess_count} guesses!")
        elif state.mistake_count >= self.MAX_MISTAKES:
            print(f"\nGame over! You made {self.MAX_MISTAKES} mistakes.")
        elif state.invalid_count >= self.MAX_INVALID:
            print("\nGame over! Too many invalid responses.")

        self._print_solution(puzzle)

        return PuzzleResult(
            won=state.won,
            guess_count=state.guess_count,
            mistake_count=state.mistake_count,
            invalid_count=state.invalid_count,
            solved_groups=list(state.solved_groups),
            time_sec=time_sec,
            total_tokens=0,
            token_count_method="N/A",
        )

    def _grade_oneshot(self, puzzle: Puzzle,
                       groups: List[List[str]]) -> Tuple[bool, List[str], int]:
        """Grade a one-shot submission in one pass.

        Returns (is_valid, matched_colors, base_score):

        - is_valid: the structural gate the ONESHOT_INVALID marker relies on —
          exactly 4 groups of 4 words whose 16 submitted words equal the
          puzzle's words. Only puzzle.words is upper-cased for the comparison;
          submitted words arrive already upper-cased from the parsers. The set
          comparison covers duplicates and non-puzzle words at once.
        - matched_colors: colors of the puzzle groups the submission got exactly
          right; empty when the submission is invalid.
        - base_score: the number of matches for 0/1/2, and 3 for a perfect solve
          (exactly 3 matches is impossible — the 4th group is forced). The trap
          bonus is scored separately by _score_trap_claims.
        """
        submitted_words = [w for g in groups for w in g]
        is_valid = (
            len(groups) == 4
            and all(len(g) == 4 for g in groups)
            and len(submitted_words) == 16
            and set(submitted_words) == set(w.upper() for w in puzzle.words)
        )
        if not is_valid:
            return False, [], 0

        submitted_sets = [set(w.upper() for w in g) for g in groups]
        matched_colors = [
            grp.color for grp in puzzle.groups
            if set(w.upper() for w in grp.words) in submitted_sets
        ]
        groups_correct = len(matched_colors)
        return True, matched_colors, (3 if groups_correct == 4 else groups_correct)

    def _score_oneshot_submission(self, puzzle: Puzzle,
                                  content: str) -> Tuple[_OneshotOutcome, _Verdict]:
        """Parse and score a one-shot submission.

        Returns the game-logic outcome plus the verdict that carries its result
        string and the score fields attached to the log and telemetry.
        """
        groups = self._parse_oneshot_response(content)
        is_valid, matched_colors, score = self._grade_oneshot(puzzle, groups)
        groups_correct = len(matched_colors)
        won = (groups_correct == 4)

        if not is_valid:
            # A structurally invalid answer scores 0 overall — the trap
            # bonus is forfeited along with the base score.
            invalid_count = 1
            mistake_count = 0
            trap_bonus = 0
            trap_claims = None
            solved_groups: List[str] = []
            result = f"ONESHOT_INVALID_MAX_{puzzle.max_score}"
        else:
            invalid_count = 0
            mistake_count = 4 - groups_correct
            solved_groups = matched_colors
            trap_claims = self._parse_oneshot_traps(content)
            trap_bonus = self._score_trap_claims(puzzle, trap_claims)
            score += trap_bonus
            # MAX carries the per-puzzle ceiling (5 reviewed / 3 unreviewed)
            # so downstream aggregation doesn't have to guess it.
            result = (f"ONESHOT_SCORE_{score}_GROUPS_{groups_correct}"
                      f"_TRAP_{trap_bonus}_MAX_{puzzle.max_score}")

        outcome = _OneshotOutcome(
            won=won,
            score=score,
            groups_correct=groups_correct,
            trap_bonus=trap_bonus,
            mistake_count=mistake_count,
            invalid_count=invalid_count,
            solved_groups=solved_groups,
        )
        score_fields = {"score": score, "groups_correct": groups_correct,
                        "trap_bonus": trap_bonus}
        verdict = _Verdict(
            result=result,
            guess_text=self._extract_oneshot_answer_text(content),
            log_extra={
                **score_fields,
                "trap_claims": ([] if trap_claims is None
                                else [", ".join(c) for c in trap_claims] or ["N/A"]),
            },
            telemetry_extra=score_fields,
        )
        return outcome, verdict

    def _extract_oneshot_answer_text(self, content: str) -> str:
        """Extract the <answer> block for the exchange log's `guess` field.

        Strips thinking blocks first so a decoy <answer> example inside reasoning
        isn't logged as the guess (scoring already does the same).
        """
        log_cleaned = strip_thinking(content)
        answer_match = re.search(r'<answer>(.*?)</answer>', log_cleaned, re.IGNORECASE | re.DOTALL)
        return answer_match.group(1).strip() if answer_match else content

    def _run_puzzle_oneshot_ai(self, puzzle: Puzzle, model_name: str, rng: random.Random,
                               attempt: Optional[int] = None) -> PuzzleResult:
        """Run a single puzzle in one-shot mode with an AI model.

        One scored submission per puzzle: the model sorts all 4 groups at once
        and gets no feedback about correctness. Base score 0/1/2/3 (perfect = 3)
        plus a 2-point trap bonus.

        The only feedback allowed is structural. Before scoring, the response is
        linted against the RESPONSE FORMAT (see linter.lint_oneshot). A response
        with no final answer gets a continuation that preserves the full prior
        completion and tells the model to stop reasoning and emit the complete
        answer. Other failures ask for only the bad segment and splice it back
        into the original response. Only the final content is scored.

        See _puzzle_context for the `attempt` semantics.
        """
        ctx = self._puzzle_context(puzzle, model_name, attempt)
        messages = self._build_initial_messages(puzzle, rng)
        base_messages = [message.copy() for message in messages]
        outcome = _OneshotOutcome()

        start_time = time.time()
        self._emit_puzzle_start(puzzle, ctx)

        # Repair-loop state. `merged` is the running full response; `segment` is
        # the block the model was last asked to re-send (None on the first turn,
        # i.e. nothing to splice into yet).
        merged = ""
        segment: Optional[str] = None
        finish_retry = False
        feedback = ""
        lint_retries = 0
        puzzle_words = [w.upper() for w in puzzle.words]

        def verdict_fn(content: str, structured: Dict[str, str]) -> _Verdict:
            nonlocal outcome, merged, segment, finish_retry, feedback
            if finish_retry:
                # A missing answer means the prior completion was unfinished,
                # not that there is a small answer segment to splice. The
                # continuation gets to replace the incomplete response.
                merged = content
            else:
                merged = content if segment is None else splice_segment(merged, content, segment)

            lint = lint_oneshot(merged, puzzle_words)
            if not lint.ok and lint_retries < self.MAX_LINT_RETRIES:
                failure = lint.failures[0]
                finish_retry = failure.rule == "answer.missing_tag"
                segment = None if finish_retry else failure.segment
                feedback = feedback_message(lint, "json" if self.structured_output else "xml")
                # Deliberately not an ONESHOT*/INVALID* string: aggregation keys
                # off those prefixes, and this turn is neither a scored
                # submission nor a counted invalid — it is a repair request.
                return _Verdict(
                    result=f"LINT_RETRY_{failure.rule}",
                    guess_text=self._extract_oneshot_answer_text(merged),
                    log_extra={"lint_rule": failure.rule,
                               "lint_segment": failure.segment,
                               "lint_retry": lint_retries + 1},
                )

            segment = None
            outcome, verdict = self._score_oneshot_submission(puzzle, merged)
            verdict.log_extra["lint_retries"] = lint_retries
            return verdict

        while True:
            exchange = self._run_exchange(
                ctx, puzzle, messages,
                verdict_fn=verdict_fn,
                # 0 for the first submission, then 1 and 2 for the repair turns:
                # a per-puzzle attempt index, so the log viewer keeps the turns in
                # order and distinguishable instead of stacking three "Guess 0"s.
                guess_index_fn=lambda: lint_retries,
                # Mode marker: without it, a run whose every call errors has no
                # ONESHOT_* completion strings and the MotherDuck aggregation would
                # misclassify it as classic. MAX carries the per-puzzle score ceiling.
                error_payload_extra={"result": f"ONESHOT_API_ERROR_MAX_{puzzle.max_score}"},
            )
            if not exchange.ok or not exchange.verdict.result.startswith("LINT_RETRY_"):
                break
            if finish_retry:
                # This is a genuine continuation. Keep the entire assistant
                # completion so a reasoning model can finish its own analysis,
                # and so cacheable conversation prefixes remain intact.
                # An empty assistant turn can be rejected by providers; say
                # plainly that nothing came back.
                messages.append({"role": "assistant", "content": exchange.content or _EMPTY_TURN})
                messages.append({"role": "user", "content": feedback})
            else:
                # Segment repairs do not need the generation that led to an
                # already-present answer. Avoid replaying that reasoning.
                messages = base_messages + [
                    {"role": "assistant", "content": self._compact_repair_context(exchange.content)},
                    {"role": "user", "content": feedback},
                ]
            lint_retries += 1

        if exchange.ok:
            self._emit_puzzle_finish(puzzle, ctx, won=outcome.won)
        # else: _run_exchange already moved the task to FAILED, and `outcome` is
        # still its zero default — only scoring fills it in, and scoring ends the
        # loop. The failed call claims no tokens or cost (its error path
        # accumulates backoff only), while earlier lint-repair exchanges that did
        # succeed stay claimed in ctx.totals. Either way the puzzle contributes
        # its score ceiling, so a partially-failed run's max_score stays honest.
        return PuzzleResult(
            won=outcome.won,
            guess_count=1 if exchange.ok else 0,
            mistake_count=outcome.mistake_count,
            invalid_count=outcome.invalid_count,
            solved_groups=outcome.solved_groups,
            time_sec=time.time() - start_time,
            **asdict(ctx.totals),
            lint_retries=lint_retries,
            score=outcome.score,
            groups_correct=outcome.groups_correct,
            trap_bonus=outcome.trap_bonus,
            max_score=puzzle.max_score,
        )

    def _run_puzzle_oneshot_interactive(self, puzzle: Puzzle) -> PuzzleResult:
        """Run a single puzzle in one-shot interactive mode."""
        self._show_interactive_prompt(puzzle, [
            "\nYou are now playing as the AI model. Submit all 4 groups.",
            "Enter each group as 4 words separated by commas.\n",
        ])

        start_time = time.time()

        groups: List[List[str]] = []
        for i in range(4):
            try:
                user_input = input(f"Group {i + 1}/4: ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\nQuitting...")
                break
            words = [word.strip().upper() for word in user_input.split(',')]
            words = [word for word in words if word]
            groups.append(words)

        is_valid, solved_groups, score = self._grade_oneshot(puzzle, groups)
        groups_correct = len(solved_groups)
        won = (groups_correct == 4)

        # Trap claim (only when the puzzle has been reviewed for traps)
        trap_bonus = 0
        if puzzle.trap_groups is not None and is_valid:
            print("\nTrap: enter your single most likely trap set (4 comma-separated words),")
            print("'N/A' if you believe there are none, or blank to skip.")
            try:
                line = input("Trap set: ").strip()
            except (KeyboardInterrupt, EOFError):
                line = ""
            trap_text = f"<traps>\n{line}\n</traps>" if line else ""
            trap_claims = self._parse_oneshot_traps(trap_text)
            trap_bonus = self._score_trap_claims(puzzle, trap_claims)
            score += trap_bonus

        time_sec = time.time() - start_time
        print(f"\nScore: {score}/{puzzle.max_score} "
              f"({groups_correct}/4 groups correct, trap bonus {trap_bonus})")

        self._print_solution(puzzle)

        return PuzzleResult(
            won=won,
            guess_count=1,
            mistake_count=4 - groups_correct if is_valid else 0,
            invalid_count=0 if is_valid else 1,
            solved_groups=solved_groups,
            time_sec=time_sec,
            total_tokens=0,
            token_count_method="N/A",
            score=score,
            groups_correct=groups_correct,
            trap_bonus=trap_bonus,
            max_score=puzzle.max_score,
        )

    def _process_guess(self, state: GameState, response: str) -> str:
        """
        Process a guess and update game state.

        Args:
            state: Current game state
            response: Raw response from model or user

        Returns:
            Result string: "CORRECT", "INCORRECT", or detailed invalid response message
        """
        words = self._parse_response(response)

        validation_error = self._validate_guess(state, words)
        if validation_error:
            state.invalid_count += 1
            # Get remaining words (not from solved groups)
            remaining_words = self._get_remaining_words(state)
            invalid_message = f"INVALID_RESPONSE: {validation_error}. Available words: {', '.join(sorted(remaining_words))}. You provided: {', '.join(words) if words else 'no valid words'}"
            if state.invalid_count >= self.MAX_INVALID:
                state.finished = True
            return invalid_message

        state.guess_count += 1

        for group in state.puzzle.groups:
            if set(words) == set(group.words):
                state.solved_groups.add(group.color)
                if len(state.solved_groups) >= 4:
                    state.finished = True
                    state.won = True
                    return "CORRECT"
                else:
                    return "CORRECT. NEXT GUESS?"

        # Incorrect guess — check if one away from any unsolved group
        one_away = False
        for group in state.puzzle.groups:
            if group.color not in state.solved_groups:
                overlap = len(set(words) & set(w.upper() for w in group.words))
                if overlap == 3:
                    one_away = True
                    break

        state.mistake_count += 1
        if state.mistake_count >= self.MAX_MISTAKES:
            state.finished = True

        remaining_guesses = self.MAX_MISTAKES - state.mistake_count
        if one_away:
            return f"INCORRECT - ONE AWAY. {remaining_guesses} INCORRECT GUESSES REMAINING."
        return f"INCORRECT. {remaining_guesses} INCORRECT GUESSES REMAINING."

    def _parse_response(self, response: str) -> List[str]:
        """Parse response into list of words, handling structured XML format."""
        # Strip <thinking>/<think> blocks first (including unclosed ones, from
        # truncated responses) so that any <guess> examples inside reasoning
        # don't get picked up by the guess regex.
        cleaned = strip_thinking(response)

        guess_match = re.search(r'<guess>(.*?)</guess>', cleaned, re.IGNORECASE | re.DOTALL)
        if guess_match:
            guess_text = guess_match.group(1).strip()
            words = [word.strip().upper() for word in guess_text.split(',')]
            return [word for word in words if word]

        # Fallback: try to find 4 comma-separated words in ALL CAPS
        caps_pattern = r'\b[A-Z][A-Z\s]*\b(?:\s*,\s*[A-Z][A-Z\s]*\b){3}'
        caps_match = re.search(caps_pattern, cleaned)
        if caps_match:
            words = [word.strip().upper() for word in caps_match.group().split(',')]
            return [word for word in words if word]

        # Final fallback: original comma-split logic
        words = [word.strip().upper() for word in cleaned.split(',')]
        return [word for word in words if word]

    def _parse_structured_response(self, response: str) -> Dict[str, str]:
        """
        Parse structured response into components.

        Returns:
            Dict with 'thinking', 'guess', and 'confidence' keys
        """
        result = {
            'thinking': '',
            'guess': '',
            'confidence': ''
        }

        thinking_match = re.search(r'<think(?:ing)?>(.*?)</think(?:ing)?>', response, re.IGNORECASE | re.DOTALL)
        if thinking_match:
            result['thinking'] = thinking_match.group(1).strip()

        guess_match = re.search(r'<guess>(.*?)</guess>', response, re.IGNORECASE | re.DOTALL)
        if guess_match:
            result['guess'] = guess_match.group(1).strip()

        confidence_match = re.search(r'<confidence>(.*?)</confidence>', response, re.IGNORECASE | re.DOTALL)
        if confidence_match:
            result['confidence'] = confidence_match.group(1).strip()

        return result

    def _parse_oneshot_response(self, response: str) -> List[List[str]]:
        """
        Parse a one-shot response into a list of word-groups.

        Extracts the <answer> block, splitting it into one group per non-empty
        line and each line into comma-separated, upper-cased words. Falls back to
        scanning for lines of four comma-separated ALL CAPS words when no <answer>
        tag is present. The returned groups may be malformed — structural
        validation happens in _grade_oneshot.
        """
        # Strip <thinking>/<think> blocks first (including unclosed ones) so that
        # any example answers inside reasoning don't get picked up below.
        cleaned = strip_thinking(response)

        answer_match = re.search(r'<answer>(.*?)</answer>', cleaned, re.IGNORECASE | re.DOTALL)
        if answer_match:
            answer_text = answer_match.group(1).strip()
            groups = []
            for line in answer_text.splitlines():
                if not line.strip():
                    continue
                words = [word.strip().upper() for word in line.split(',')]
                words = [word for word in words if word]
                groups.append(words)
            return groups

        # Fallback: scan for ALL-CAPS lines of exactly 4 comma-separated words.
        # Strip <traps>/<confidence> blocks first — trap-claim lines look exactly
        # like answer lines and would otherwise be scanned as extra groups,
        # turning a valid tagless answer into a structural invalid.
        cleaned = re.sub(r'<traps>.*?</traps>', '', cleaned, flags=re.IGNORECASE | re.DOTALL)
        cleaned = re.sub(r'<traps>.*', '', cleaned, flags=re.IGNORECASE | re.DOTALL)
        cleaned = re.sub(r'<confidence>.*?</confidence>', '', cleaned, flags=re.IGNORECASE | re.DOTALL)
        # Comma-split rather than a letters-only regex so canonical words with
        # punctuation (N.F.L., GREEK/ROMAN GOD, FOUR-LETTER WORDS) survive.
        # Requiring the line to be its own uppercase keeps prose out.
        groups = []
        for line in cleaned.splitlines():
            line = line.strip()
            if not line or ',' not in line or line != line.upper():
                continue
            words = [w.strip() for w in line.split(',') if w.strip()]
            if len(words) == 4:
                groups.append(words)
        return groups

    def _parse_oneshot_traps(self, response: str) -> Optional[List[List[str]]]:
        """
        Parse the optional <traps> block from a one-shot response.

        Returns:
            None when no <traps> block is present (no claim made — no bonus,
            not voided). [] when the model explicitly claims there are no traps
            (a line reading N/A, NA, or NONE). Otherwise one word-list per
            non-empty line (validity is judged in _score_trap_claims).
        """
        cleaned = strip_thinking(response)

        traps_match = re.search(r'<traps>(.*?)</traps>', cleaned, re.IGNORECASE | re.DOTALL)
        if not traps_match:
            return None

        lines = [ln.strip() for ln in traps_match.group(1).splitlines() if ln.strip()]
        if not lines:
            return None
        # Sentinel on the FIRST line wins regardless of trailing lines — only
        # the first claim is ever judged, so extra lines after N/A are ignored
        # just like extra claims after a word set.
        if TRAP_SENTINEL.fullmatch(lines[0]):
            return []

        claims = []
        for line in lines:
            words = [w.strip().upper() for w in line.split(',')]
            claims.append([w for w in words if w])
        return claims

    def _score_trap_claims(self, puzzle: Puzzle, claims: Optional[List[List[str]]]) -> int:
        """
        Score trap claims against the puzzle's annotated trap ground truth.

        Rules (max one bonus of 2 per puzzle):
        - Puzzle not reviewed for traps (trap_groups is None) or no claim made
          (claims is None): 0.
        - Explicit "no traps" claim ([]): +2 iff the puzzle truly has no traps.
        - Otherwise ONLY THE FIRST claim is judged (the prompt asks for a single
          best trap set; extra lines are ignored). The claim is correct — and
          earns +2 — when it is exactly 4 words, is a subset of an annotated
          trap set (supersets of 5+ mark overloaded categories), is not a real
          group, and takes at most 2 words from any single real group (a "real
          group with one swap" is not a trap). An incorrect claim scores 0.
        """
        if puzzle.trap_groups is None or claims is None:
            return 0

        trap_sets = [frozenset(w.upper() for w in t) for t in puzzle.trap_groups]
        if claims == []:
            return 2 if not trap_sets else 0

        group_sets = [frozenset(w.upper() for w in g.words) for g in puzzle.groups]
        claim = frozenset(claims[0])
        correct = (
            # Exactly 4 words as SUBMITTED — a 5-token line with a duplicate
            # collapses to a 4-element set and must not sneak past the gate.
            len(claims[0]) == 4
            and len(claim) == 4
            and claim not in group_sets
            # A trap is a cross-cutting category: never 3+ words from a single
            # real group. Enforced here so annotation mistakes can't score.
            and all(len(claim & g) <= 2 for g in group_sets)
            and any(claim <= trap for trap in trap_sets)
        )
        return 2 if correct else 0

    def _validate_guess(self, state: GameState, words: List[str]) -> Optional[str]:
        """
        Validate a guess.

        Returns:
            Error message if invalid, None if valid
        """
        if len(words) != 4:
            return f"Expected 4 words, got {len(words)}"

        if len(set(words)) != 4:
            return "Duplicate words not allowed"

        puzzle_words = set(word.upper() for word in state.puzzle.words)
        for word in words:
            if word not in puzzle_words:
                return f"Word '{word}' not in puzzle"

        solved_words = self._solved_words(state)
        for word in words:
            if word in solved_words:
                return f"Word '{word}' is from an already solved group"

        return None

    def _render_prompt_template(self, puzzle_id: int, difficulty: float, words: List[str]) -> str:
        """Render the whole prompt template with puzzle data.

        The model path builds messages from the pre-split parts; this full render
        is what interactive mode shows the human player.
        """
        return _fill_placeholders(self.prompt_template, puzzle_id, difficulty, words)

    def _ensure_rank_logger(self, model_name: str) -> None:
        """Set up the run_id and logger for a ranking invocation, once.

        Timestamps the base id so each rank invocation gets its own run_id (and
        OpenRouter session key), matching the eval `run` path.
        """
        if self.logger is None:
            self.run_id = f"rank_{_utc_now().strftime('%Y-%m-%dT%H-%M-%S')}_{model_name}"
            self.logger = setup_logger(self.log_path, self.run_id, verbose=self.verbose)

    def rank_puzzle(
        self, puzzle_id: int, runs: int, model_name: str
    ) -> PuzzleDifficultyResult:
        """
        Rank a puzzle's difficulty by running it multiple times.

        Public API that accepts a puzzle_id. Delegates to _rank_puzzle().
        """
        self._ensure_rank_logger(model_name)

        puzzle_map = {p.id: p for p in self.puzzles}
        if puzzle_id not in puzzle_map:
            raise ValueError(f"Puzzle ID {puzzle_id} not found")
        return self._rank_puzzle(puzzle_map[puzzle_id], runs, model_name)

    def _rank_puzzle(
        self, puzzle: Puzzle, runs: int, model_name: str
    ) -> PuzzleDifficultyResult:
        """Rank a single puzzle by running it multiple times."""
        wins = 0
        total_guesses = 0
        total_mistakes = 0

        for i in range(runs):
            run_rng = random.Random(self.seed + puzzle.id + i)
            stats = self._run_puzzle_ai(puzzle, model_name, run_rng, attempt=i)

            if stats.won:
                wins += 1
            total_guesses += stats.guess_count
            total_mistakes += stats.mistake_count

        return PuzzleDifficultyResult(
            puzzle_id=puzzle.id,
            runs=runs,
            wins=wins,
            solve_rate=wins / runs if runs > 0 else 0.0,
            avg_guesses=total_guesses / runs if runs > 0 else 0.0,
            avg_mistakes=total_mistakes / runs if runs > 0 else 0.0,
            model=model_name,
        )

    def rank_all_puzzles(
        self, runs_per_puzzle: int, model_name: str, threads: int = 1
    ) -> List[PuzzleDifficultyResult]:
        """
        Rank all puzzles by difficulty.

        Returns:
            List of PuzzleDifficultyResult sorted by solve_rate ascending (hardest first)
        """
        self._ensure_rank_logger(model_name)

        all_puzzles = list(self.puzzles)

        if threads <= 1:
            results = [self._rank_puzzle(p, runs_per_puzzle, model_name) for p in all_puzzles]
            return sorted(results, key=lambda r: r.solve_rate)

        results: List[PuzzleDifficultyResult] = []
        with ThreadPoolExecutor(max_workers=threads) as executor:
            futures = {
                executor.submit(self._rank_puzzle, p, runs_per_puzzle, model_name): p
                for p in all_puzzles
            }
            for future in as_completed(futures):
                results.append(future.result())

        return sorted(results, key=lambda r: r.solve_rate)

    def _solved_words(self, state: GameState) -> Set[str]:
        """Upper-cased words belonging to groups already solved in this game."""
        return {
            word.upper()
            for group in state.puzzle.groups if group.color in state.solved_groups
            for word in group.words
        }

    def _get_remaining_words(self, state: GameState) -> List[str]:
        """Get words that are still available (not from solved groups)."""
        all_words = set(word.upper() for word in state.puzzle.words)
        return list(all_words - self._solved_words(state))
