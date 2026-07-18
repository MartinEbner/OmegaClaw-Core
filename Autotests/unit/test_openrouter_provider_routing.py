"""In-process unit tests for the env-configurable OpenRouter provider
routing block in providers/openrouter.py (_env_flag /
_provider_routing_from_env / the `provider` key in _openrouter_extra_body).

No container, no network, no token — the module is loaded by file path
(same in-process pattern as mock_websocket/test_wschat_unit.py) with its
third-party/bot-runtime imports (openai, lib_llm_ext, pluginapi) replaced
by minimal stubs, so these are CI-eligible alongside test_comm / test_llm.

Covers the contract:
  - no OPENROUTER_* routing variables set => no `provider` key and a
    request body identical to previous behavior (the mergability
    guarantee);
  - each variable contributes exactly its key; combinations compose;
  - explicit false values are still sent (false != unset);
  - order parsing tolerates whitespace, literal quotes, and empty
    entries; an all-whitespace list contributes nothing;
  - boolean parsing accepts true/1/yes/on and false/0/no/off in any
    case; empty means unset; unrecognized values parse as false with a
    greppable [OPENROUTER_ROUTING] warning (once per variable, not per
    request).
"""
import importlib.util
import logging
import os
import sys
import types

import pytest

# providers/openrouter.py imports src.logger, so the repo root must be
# importable even when pytest is invoked from Autotests/ (as CI does).
REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

MODULE_PATH = os.path.join(REPO_ROOT, "providers", "openrouter.py")

ROUTING_VARS = (
    "OPENROUTER_ZDR",
    "OPENROUTER_PROVIDER_ORDER",
    "OPENROUTER_ALLOW_FALLBACKS",
    "OPENROUTER_REQUIRE_PARAMETERS",
)


def _stub_modules(monkeypatch):
    """Minimal stand-ins for the module's non-stdlib imports."""
    fake_openai = types.ModuleType("openai")
    fake_openai.OpenAI = type("OpenAI", (), {"__init__": lambda self, *a, **k: None})

    fake_llm = types.ModuleType("lib_llm_ext")
    fake_llm.AIProvider = type("AIProvider", (), {"__init__": lambda self, *a, **k: None})
    fake_llm._split_system_user = lambda content: ("", content)
    fake_llm._stable_cache_key = lambda *a: "stub-cache-key"
    fake_llm._merge_dicts = lambda a, b: {**(a or {}), **(b or {})}

    fake_plugin = types.ModuleType("pluginapi")
    fake_plugin.LLMProvider = type("LLMProvider", (), {"__init__": lambda self, *a, **k: None})
    fake_plugin.registerLLMProvider = lambda *a, **k: None

    monkeypatch.setitem(sys.modules, "openai", fake_openai)
    monkeypatch.setitem(sys.modules, "lib_llm_ext", fake_llm)
    monkeypatch.setitem(sys.modules, "pluginapi", fake_plugin)


@pytest.fixture()
def openrouter(monkeypatch):
    # Fresh module per test; isolate from any OPENROUTER_* vars in the
    # invoking environment (incl. SESSION_ID, which affects the body).
    for var in ROUTING_VARS + ("OPENROUTER_SESSION_ID", "OPENROUTER_CACHE_TTL"):
        monkeypatch.delenv(var, raising=False)
    _stub_modules(monkeypatch)
    spec = importlib.util.spec_from_file_location("openrouter_under_test", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _impl(openrouter, model="z-ai/glm-5.2"):
    inst = openrouter.OpenRouterProviderImpl.__new__(openrouter.OpenRouterProviderImpl)
    inst._model_name = model
    return inst


def test_no_env_means_no_provider_key_and_unchanged_body(openrouter):
    assert openrouter._provider_routing_from_env() == {}
    body = _impl(openrouter)._openrouter_extra_body("prompt text", 6000)
    assert "provider" not in body
    # the full body equals the pre-change shape for this input
    assert body == {
        "reasoning": {"enabled": True, "max_tokens": 6000, "exclude": True}
    }


def test_single_variables_contribute_single_keys(openrouter, monkeypatch):
    monkeypatch.setenv("OPENROUTER_ZDR", "true")
    assert openrouter._provider_routing_from_env() == {"zdr": True}
    monkeypatch.delenv("OPENROUTER_ZDR")

    monkeypatch.setenv("OPENROUTER_PROVIDER_ORDER", "deepinfra")
    assert openrouter._provider_routing_from_env() == {"order": ["deepinfra"]}
    monkeypatch.delenv("OPENROUTER_PROVIDER_ORDER")

    monkeypatch.setenv("OPENROUTER_ALLOW_FALLBACKS", "false")
    assert openrouter._provider_routing_from_env() == {"allow_fallbacks": False}
    monkeypatch.delenv("OPENROUTER_ALLOW_FALLBACKS")

    monkeypatch.setenv("OPENROUTER_REQUIRE_PARAMETERS", "1")
    assert openrouter._provider_routing_from_env() == {"require_parameters": True}


def test_full_combination_matrix(openrouter, monkeypatch):
    monkeypatch.setenv("OPENROUTER_ZDR", "true")
    monkeypatch.setenv("OPENROUTER_PROVIDER_ORDER", "deepinfra, novita/fp8")
    monkeypatch.setenv("OPENROUTER_ALLOW_FALLBACKS", "true")
    monkeypatch.setenv("OPENROUTER_REQUIRE_PARAMETERS", "true")
    assert openrouter._provider_routing_from_env() == {
        "zdr": True,
        "order": ["deepinfra", "novita/fp8"],
        "allow_fallbacks": True,
        "require_parameters": True,
    }
    body = _impl(openrouter)._openrouter_extra_body("prompt text", 6000)
    assert body["provider"] == {
        "zdr": True,
        "order": ["deepinfra", "novita/fp8"],
        "allow_fallbacks": True,
        "require_parameters": True,
    }
    # pre-existing keys are untouched
    assert body["reasoning"] == {"enabled": True, "max_tokens": 6000, "exclude": True}


def test_explicit_false_is_sent_not_dropped(openrouter, monkeypatch):
    monkeypatch.setenv("OPENROUTER_ZDR", "false")
    monkeypatch.setenv("OPENROUTER_ALLOW_FALLBACKS", "no")
    assert openrouter._provider_routing_from_env() == {
        "zdr": False,
        "allow_fallbacks": False,
    }


def test_order_parsing_whitespace_and_empties(openrouter, monkeypatch):
    monkeypatch.setenv("OPENROUTER_PROVIDER_ORDER", " deepinfra ,  novita/fp8,,baseten , ")
    assert openrouter._provider_routing_from_env() == {
        "order": ["deepinfra", "novita/fp8", "baseten"]
    }
    # naive .env files that keep literal quotes are tolerated, same as booleans
    monkeypatch.setenv("OPENROUTER_PROVIDER_ORDER", '"deepinfra" , "novita/fp8"')
    assert openrouter._provider_routing_from_env() == {
        "order": ["deepinfra", "novita/fp8"]
    }
    monkeypatch.setenv("OPENROUTER_PROVIDER_ORDER", " ,  , ")
    assert openrouter._provider_routing_from_env() == {}


def test_bool_parsing_spellings(openrouter, monkeypatch):
    for raw in ("true", "TRUE", "True", "1", "yes", "on", ' "true" '):
        monkeypatch.setenv("OPENROUTER_ZDR", raw)
        assert openrouter._env_flag("OPENROUTER_ZDR") is True, repr(raw)
    for raw in ("false", "FALSE", "0", "no", "off"):
        monkeypatch.setenv("OPENROUTER_ZDR", raw)
        assert openrouter._env_flag("OPENROUTER_ZDR") is False, repr(raw)
    for raw in ("", "   "):
        monkeypatch.setenv("OPENROUTER_ZDR", raw)
        assert openrouter._env_flag("OPENROUTER_ZDR") is None, repr(raw)
    monkeypatch.delenv("OPENROUTER_ZDR")
    assert openrouter._env_flag("OPENROUTER_ZDR") is None


def test_unrecognized_bool_warns_once_per_var_and_is_false(openrouter, monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    monkeypatch.setenv("OPENROUTER_ZDR", "tru")
    assert openrouter._env_flag("OPENROUTER_ZDR") is False
    assert openrouter._env_flag("OPENROUTER_ZDR") is False  # repeat call
    warnings = [r for r in caplog.records if "[OPENROUTER_ROUTING]" in r.getMessage()]
    assert len(warnings) == 1  # once per variable, not per request
    assert "OPENROUTER_ZDR" in warnings[0].getMessage()
    # a second broken variable gets its own single warning
    monkeypatch.setenv("OPENROUTER_ALLOW_FALLBACKS", "yep")
    assert openrouter._env_flag("OPENROUTER_ALLOW_FALLBACKS") is False
    assert openrouter._env_flag("OPENROUTER_ALLOW_FALLBACKS") is False
    warnings = [r for r in caplog.records if "[OPENROUTER_ROUTING]" in r.getMessage()]
    assert len(warnings) == 2
    assert "OPENROUTER_ALLOW_FALLBACKS" in warnings[1].getMessage()


def test_routing_logged_once_at_info(openrouter, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    monkeypatch.setenv("OPENROUTER_ZDR", "true")
    impl = _impl(openrouter)
    impl._openrouter_extra_body("prompt text", 6000)
    impl._openrouter_extra_body("prompt text", 6000)
    infos = [
        r
        for r in caplog.records
        if "[OPENROUTER_ROUTING] provider routing active" in r.getMessage()
    ]
    assert len(infos) == 1
    assert "zdr" in infos[0].getMessage()
