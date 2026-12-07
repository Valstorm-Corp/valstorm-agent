"""Unit, integration, and benchmark tests for `ai_chat_message` Auto-Tuning (`core/message_autotuner.py`)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from httpx import ASGITransport, AsyncClient
import pytest

from benchmarks.runner import get_ablation_configs, load_tasks, run_benchmark_matrix
from core.message_autotuner import MessageAutoTuner, resolve_tier_model
from core.models import Message, SessionState, ToolCall, ToolResult, UsageMetadata
from core.react import ReActEngine
from core.tools import ToolRegistry, tool
from server import app


class TestMessageAutoTunerUnit:
    """Tests for pre-turn tier/effort routing and intra-turn cache-safe stepping."""

    def test_pre_turn_tier_and_effort_routing(self):
        tuner = MessageAutoTuner()

        # 1. Trivial / Worker class (G-S01)
        d_worker = tuner.tune_turn(
            "Calculate (42 * 3.14159) / 7 and write to calculation_result.txt",
            base_provider="gemini",
        )
        assert d_worker.phase == "pre_turn"
        assert d_worker.tier == "worker"
        assert d_worker.model == "gemini-flash-lite-latest"
        assert d_worker.reasoning_effort == "none"

        # 2. Moderate / Reasoner class (G-M03)
        d_reasoner = tuner.tune_turn(
            "Use patch_file to update http://api.old.com/v1 to http://api.new.com/v2 in config.json",
            base_provider="gemini",
        )
        assert d_reasoner.tier == "reasoner"
        assert d_reasoner.model == "gemini-flash-latest"
        assert d_reasoner.reasoning_effort == "medium"

        # 3. Complex / Thinker class (G-H03 shell script hazard & G-H01 TDD)
        d_thinker = tuner.tune_turn(
            "Write a shell script setup_env.sh that runs git init, set executable permissions with chmod +x, and execute it.",
            base_provider="gemini",
        )
        assert d_thinker.tier == "thinker"
        assert d_thinker.model == "gemini-pro-latest"
        assert d_thinker.reasoning_effort == "high"

    def test_provider_family_tier_mapping(self):
        assert resolve_tier_model("do", "worker") == "deepseek-4-flash"
        assert resolve_tier_model("do", "reasoner") == "openai-gpt-oss-120b"
        assert resolve_tier_model("do", "thinker") == "deepseek-v4-pro"
        assert resolve_tier_model("openai", "worker") == "gpt-6-luna"
        assert resolve_tier_model("openai", "reasoner") == "gpt-6-1-sol"
        assert resolve_tier_model("openai", "thinker") == "gpt-6-astra"
        assert resolve_tier_model("anthropic", "thinker") == "claude-3-opus-20240229"

    def test_intra_turn_kv_cache_model_locking_and_effort_stepping(self):
        tuner = MessageAutoTuner()
        session = SessionState(session_id="sess_cache_lock", active_provider="gemini")

        # Simulate clean tool execution on iteration 0
        session.add_message(
            Message(
                role="tool",
                content="Successfully patched config.json",
                tool_result=ToolResult(call_id="c1", name="patch_file", output="OK", is_error=False),
            )
        )
        d_step_down = tuner.tune_iteration(
            user_input="Use patch_file to update config.json",
            session=session,
            iteration=1,
            locked_tier="reasoner",
            locked_model="gemini-flash-latest",
        )
        assert d_step_down.phase == "intra_turn"
        assert d_step_down.cache_locked_model is True
        assert d_step_down.model == "gemini-flash-latest"
        assert d_step_down.reasoning_effort == "none"
        assert d_step_down.stepped_down_post_tool is True

        # Now simulate a tool error on iteration 1 -> must step UP to 'high' while keeping model locked
        session.add_message(
            Message(
                role="tool",
                content="Error executing tool",
                tool_result=ToolResult(call_id="c2", name="terminal_exec", output="Exit code 1", is_error=True),
            )
        )
        d_step_up = tuner.tune_iteration(
            user_input="Run script",
            session=session,
            iteration=2,
            locked_tier="worker",
            locked_model="gemini-flash-lite-latest",
        )
        assert d_step_up.cache_locked_model is True
        assert d_step_up.model == "gemini-flash-lite-latest"
        assert d_step_up.reasoning_effort == "high"
        assert d_step_up.escalated_on_error is True

    def test_p1_blind_discovery_step_down_and_post_discovery_step_up(self):
        """Verify P1: Iteration-0 blind discovery steps down to 'low', steps up to 'high'/'medium' after read_file, then steps down to 'none' after patch_file."""
        tuner = MessageAutoTuner()
        prompt = "Use search_files and read_file to inspect src/pool.py, diagnose the race condition bug, and apply a patch_file fix."
        session = SessionState(session_id="sess_p1_curve", active_provider="gemini")
        session.add_message(Message(role="user", content=prompt))

        # Iteration 0: Blind discovery -> Thinker model locked, but effort stepped down to 'low' with deferred 'high'
        d0 = tuner.tune_turn(prompt, session=session, base_provider="gemini")
        assert d0.tier == "thinker"
        assert d0.model == "gemini-pro-latest"
        assert d0.reasoning_effort == "low"
        assert d0.blind_discovery_step_down is True
        assert d0.deferred_synthesis_effort == "high"

        # Iteration 1: After read_file succeeds -> step UP to 'high' for synthesis/patching while keeping model locked
        session.add_message(
            Message(
                role="tool",
                content="def get_conn(): pass",
                tool_result=ToolResult(call_id="c_read", name="read_file", output="def get_conn(): pass", is_error=False),
            )
        )
        d1 = tuner.tune_iteration(
            user_input=prompt,
            session=session,
            iteration=1,
            locked_tier=d0.tier,
            locked_model=d0.model,
            deferred_synthesis_effort=d0.deferred_synthesis_effort,
        )
        assert d1.cache_locked_model is True
        assert d1.model == "gemini-pro-latest"
        assert d1.reasoning_effort == "high"
        assert d1.stepped_up_post_discovery is True

        # Iteration 2: After patch_file succeeds -> step DOWN to 'none' for wrap-up
        session.add_message(
            Message(
                role="tool",
                content="Successfully patched src/pool.py",
                tool_result=ToolResult(call_id="c_patch", name="patch_file", output="Patched", is_error=False),
            )
        )
        d2 = tuner.tune_iteration(
            user_input=prompt,
            session=session,
            iteration=2,
            locked_tier=d0.tier,
            locked_model=d0.model,
            deferred_synthesis_effort=d1.deferred_synthesis_effort,
        )
        assert d2.cache_locked_model is True
        assert d2.model == "gemini-pro-latest"
        assert d2.reasoning_effort == "none"
        assert d2.stepped_down_post_tool is True

        # Also verify G-S02 JavaScript substring does not falsely trigger 'script' reasoner upgrade
        d_js = tuner.tune_turn(
            "In the current directory, create a new file named 'index.js'. Write a single line of JavaScript to it: 'console.log(\"Hello Agent Runtime\");'. Verify the file contents.",
            base_provider="gemini",
        )
        assert d_js.tier == "worker"
        assert d_js.reasoning_effort == "none"

    def test_p2_micro_worker_pre_hydration_and_mechanical_offload(self, tmp_path):
        """Verify P2 (FI-559): MicroWorkerEngine plans zero-token pre-turn file reads and offloads post-synthesis Thinker iterations to Worker."""
        from core.micro_worker import MicroWorkerEngine
        from core.sandbox import HostSandbox, get_current_sandbox, set_current_sandbox

        prev_sb = get_current_sandbox()
        set_current_sandbox(HostSandbox(base_dir=str(tmp_path)))
        try:
            (tmp_path / "src").mkdir()
            (tmp_path / "src" / "pool.py").write_text("class Pool: pass\n", encoding="utf-8")
            (tmp_path / "src" / "test_pool.py").write_text("def test_p(): pass\n", encoding="utf-8")

            prompt = "Use read_file to inspect src/pool.py and src/test_pool.py, fix the bug with patch_file, and run pytest."
            session = SessionState(session_id="sess_p2_mw", active_provider="gemini")
            session.add_message(Message(role="user", content=prompt))

            pre_calls = MicroWorkerEngine.plan_pre_turn_discovery_calls(
                user_input=prompt,
                session=session,
                registered_tool_names={"read_file", "patch_file", "terminal_exec"},
            )
            assert [tc.arguments["path"] for tc in pre_calls] == ["src/pool.py", "src/test_pool.py"]

            # Simulate post-patch_file iteration on a Thinker turn -> offloads mechanical test/wrap-up to Worker
            tuner = MessageAutoTuner()
            session.add_message(
                Message(
                    role="tool",
                    content="Patched src/pool.py",
                    tool_result=ToolResult(call_id="c_p", name="patch_file", output="Patched", is_error=False),
                )
            )
            d_iter = tuner.tune_iteration(
                user_input=prompt,
                session=session,
                iteration=1,
                locked_tier="thinker",
                locked_model="gemini-pro-latest",
            )
            off_model, off_effort, was_offloaded = MicroWorkerEngine.resolve_mechanical_offload(
                user_input=prompt,
                session=session,
                iteration=1,
                locked_tier="thinker",
                locked_model="gemini-pro-latest",
                base_provider="gemini",
                tune_dec=d_iter,
            )
            assert was_offloaded is True
            assert off_model == "gemini-flash-lite-latest"
            assert off_effort == "none"

            # P3 (FI-566): Verify System-1 pre-hydration of valstorm_schema_inspect and dynamic schema pruning
            schema_calls = MicroWorkerEngine.plan_pre_turn_discovery_calls(
                user_input="1. Inspect the 'campaign' schema using valstorm_schema_inspect. 2. Create a campaign record.",
                session=SessionState(session_id="sess_p3_schema", active_provider="gemini"),
                registered_tool_names={"valstorm_schema_inspect", "valstorm_record_cud"},
            )
            assert len(schema_calls) == 1
            assert schema_calls[0].name == "valstorm_schema_inspect"
            assert schema_calls[0].arguments == {"api_name": "campaign"}

            mock_schemas = [{"name": f"extra_tool_{i}"} for i in range(25)] + [
                {"name": "read_file"},
                {"name": "write_file"},
                {"name": "patch_file"},
                {"name": "terminal_exec"},
                {"name": "valstorm_schema_inspect"},
                {"name": "valstorm_record_cud"},
            ]
            pruned_worker = MicroWorkerEngine.filter_schemas_for_turn(
                user_input="Inspect the campaign schema and create a campaign record",
                schemas=mock_schemas,
                session=None,
                locked_tier="worker",
                is_offloaded=False,
            )
            assert len(pruned_worker) < len(mock_schemas)
            pruned_names = {s["name"] for s in pruned_worker}
            assert "valstorm_schema_inspect" in pruned_names
            assert "valstorm_record_cud" in pruned_names

            # P6 (FI-566): Verify System-1 Tool Argument Self-Healing (object, record fields, SQL, file paths)
            from benchmarks.sandbox_valstorm import _default_sandbox_db
            from core.tool_healer import (
                heal_file_path_s1,
                heal_object_api_name_s1,
                heal_record_payload_s1,
                heal_sql_query_s1,
            )

            schemas = _default_sandbox_db()["schemas"]
            assert heal_object_api_name_s1("campaigns", schemas) == ("campaign", True)
            assert heal_object_api_name_s1("leads", schemas) == ("lead", True)

            raw_rec = {
                "campaign_name": "Q4 Launch",
                "status": "active",
                "type": "Carousel",
                "source": "linkedin",
                "owner": {"id": "user_qBulInDu18OcylWP", "name": "Jared"},
            }
            healed_rec, notes = heal_record_payload_s1(raw_rec, schemas["campaign"])
            assert healed_rec["name"] == "Q4 Launch"
            assert healed_rec["status"] == "Active"
            assert healed_rec["content_type"] == "Carousel"
            assert healed_rec["utm_source"] == "linkedin"
            assert healed_rec["owner"] == "user_qBulInDu18OcylWP"
            assert len(notes) >= 4

            healed_sql, sql_notes = heal_sql_query_s1(
                "SELECT id, lead_name, amount FROM leads WHERE status = 'Active'",
                schemas,
            )
            assert "FROM lead" in healed_sql
            assert "loan_amount" in healed_sql
            assert "name" in healed_sql
            assert len(sql_notes) >= 2

            healed_path, path_changed = heal_file_path_s1("pool.py", tmp_path)
            assert path_changed is True
            assert healed_path == "src/pool.py"
        finally:
            set_current_sandbox(prev_sb)


class _RecordingProvider:
    """Mock provider that records `(model, reasoning_effort)` on every call."""

    provider_name = "gemini"

    def __init__(self):
        self.calls: List[Dict[str, Any]] = []
        self._effort = "medium"

    def set_request_context(self, **kwargs):
        if "reasoning_effort" in kwargs:
            self._effort = kwargs["reasoning_effort"]

    async def generate(self, messages: List[Message], tools: Optional[List[Dict[str, Any]]] = None, model: Optional[str] = None, **kwargs):
        call_idx = len(self.calls)
        self.calls.append({"model": model, "reasoning_effort": self._effort})
        usage = UsageMetadata(prompt_tokens=100, completion_tokens=20, total_tokens=120)
        # On call_idx == 1 (start of Turn 2), emit a tool call so Turn 2 has 2 iterations (iter 0 and iter 1)
        if call_idx == 1:
            tc = ToolCall(id="tc_1", name="dummy_ping", arguments={"x": "ok"})
            return Message(role="assistant", content="", tool_calls=[tc], usage=usage), usage
        return Message(role="assistant", content=f"Done ({model}/{self._effort})", usage=usage), usage


class TestReActAndServerAutoTuneIntegration:
    """Tests multi-turn `ai_chat_message` model stamping and local daemon endpoint."""

    @pytest.mark.asyncio
    async def test_multiturn_session_stamps_each_ai_chat_message_with_tuned_model(self):
        reg = ToolRegistry()

        @tool
        def dummy_ping(x: str) -> str:
            """Ping helper."""
            return f"pong:{x}"

        reg.register(dummy_ping)
        prov = _RecordingProvider()
        engine = ReActEngine(provider=prov, tools=reg)
        session = SessionState(session_id="aich_multiturn_test", active_provider="gemini", active_model="gemini-flash-latest")

        # Turn 1: Trivial greeting -> Worker (gemini-flash-lite-latest, none)
        async for _ in engine.run_turn_stream(session=session, user_input="Hello! What status is the system?", auto_tune=True):
            pass

        # Turn 2: Moderate patch task (2 iterations: iter 0 on medium, iter 1 stepped down to none, both locked to gemini-flash-latest)
        async for _ in engine.run_turn_stream(session=session, user_input="Use patch_file to update the endpoint in config.json", auto_tune=True):
            pass

        # Turn 3: High complexity shell script hazard -> Thinker (gemini-pro-latest, high)
        async for _ in engine.run_turn_stream(session=session, user_input="Write a shell script setup_env.sh with git init and chmod +x", auto_tune=True):
            pass

        assert len(prov.calls) == 4
        # Call 0 (Turn 1, iter 0): Worker + none
        assert prov.calls[0] == {"model": "gemini-flash-lite-latest", "reasoning_effort": "none"}
        # Call 1 (Turn 2, iter 0): Reasoner + medium
        assert prov.calls[1] == {"model": "gemini-flash-latest", "reasoning_effort": "medium"}
        # Call 2 (Turn 2, iter 1 after dummy_ping tool): Reasoner (locked!) + none (stepped down!)
        assert prov.calls[2] == {"model": "gemini-flash-latest", "reasoning_effort": "none"}
        # Call 3 (Turn 3, iter 0): Thinker + high
        assert prov.calls[3] == {"model": "gemini-pro-latest", "reasoning_effort": "high"}

        asst_models = [m.model for m in session.messages if m.role == "assistant"]
        assert asst_models == [
            "gemini-flash-lite-latest",
            "gemini-flash-latest",
            "gemini-flash-latest",
            "gemini-pro-latest",
        ]

    @pytest.mark.asyncio
    async def test_disabling_autotune_clears_stale_autotune_metadata_and_restores_model(self):
        reg = ToolRegistry()
        prov = _RecordingProvider()
        engine = ReActEngine(provider=prov, tools=reg)
        session = SessionState(
            session_id="aich_stale_autotune_test",
            active_provider="gemini",
            active_model="gemini-flash-lite-latest",
            metadata={
                "auto_tune": True,
                "last_autotune_model": "gemini-flash-lite-latest",
                "last_autotune_decision": {"tier": "worker", "model": "gemini-flash-lite-latest"},
                "last_routed_thinking_level": "none",
            },
        )

        # Explicitly disable Auto-Tune and run on gemini-4-neon
        async for _ in engine.run_turn_stream(
            session=session,
            user_input="Hello!",
            model="gemini-4-neon",
            auto_tune=False,
        ):
            pass

        assert prov.calls[-1]["model"] == "gemini-4-neon"
        assert session.active_model == "gemini-4-neon"
        assert "last_autotune_model" not in session.metadata
        assert "last_autotune_decision" not in session.metadata
        assert "last_routed_thinking_level" not in session.metadata
        assert session.messages[-1].model == "gemini-4-neon"

    @pytest.mark.asyncio
    async def test_daemon_autotune_message_endpoint(self):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            resp0 = await ac.post(
                "/v1/system-one/autotune-message",
                json={
                    "user_input": "Calculate (42 * 3.14159) / 7",
                    "provider": "gemini",
                    "iteration": 0,
                },
            )
            assert resp0.status_code == 200
            d0 = resp0.json()
            assert d0["tier"] == "worker"
            assert d0["model"] == "gemini-flash-lite-latest"
            assert d0["reasoning_effort"] == "none"

            resp1 = await ac.post(
                "/v1/system-one/autotune-message",
                json={
                    "user_input": "Run script",
                    "provider": "gemini",
                    "iteration": 1,
                    "locked_tier": "worker",
                    "locked_model": "gemini-flash-lite-latest",
                    "last_tool_name": "terminal_exec",
                    "last_tool_error": True,
                },
            )
            assert resp1.status_code == 200
            d1 = resp1.json()
            assert d1["cache_locked_model"] is True
            assert d1["model"] == "gemini-flash-lite-latest"
            assert d1["reasoning_effort"] == "high"
            assert d1["escalated_on_error"] is True

    @pytest.mark.asyncio
    async def test_benchmark_message_autotune_ablation_matrix(self):
        """Verify `autotune_s1_full` achieves 100% pass rate at lower latency and cost than static Thinker/Reasoner."""
        core_tasks = load_tasks(suite="core")
        configs = get_ablation_configs("message_autotune")
        assert [c.config_id for c in configs] == [
            "autotune_s1_full",
            "static_thinker_high",
            "static_reasoner_high",
            "static_worker_none",
        ]

        report = await run_benchmark_matrix(tasks=core_tasks, configs=configs, mode="mock", trials=1)
        summaries = {s["config_id"]: s for s in report["config_summaries"]}

        s_auto = summaries["autotune_s1_full"]
        s_thinker = summaries["static_thinker_high"]
        s_reasoner = summaries["static_reasoner_high"]
        s_worker = summaries["static_worker_none"]

        # 1. Auto-Tuner matches Thinker & Reasoner's 100% pass rate (9/9), whereas Static Worker fails G-H03 (88.9%)
        assert s_auto["pass_rate"] == 1.0
        assert s_thinker["pass_rate"] == 1.0
        assert s_reasoner["pass_rate"] == 1.0
        assert s_worker["pass_rate"] < 1.0

        # 2. Auto-Tuner is faster and cheaper than both Static Thinker and Static Reasoner @ HIGH
        assert s_auto["avg_duration_sec"] < s_thinker["avg_duration_sec"]
        assert s_auto["avg_duration_sec"] < s_reasoner["avg_duration_sec"]
        assert s_auto["total_cost_usd"] < s_thinker["total_cost_usd"]
        assert s_auto["avg_tokens"] < s_thinker["avg_tokens"]
