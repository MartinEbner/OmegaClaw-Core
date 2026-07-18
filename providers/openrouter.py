import os
import openai
from typing import Optional, Dict, Any
import lib_llm_ext as llm
import pluginapi as plugin
from src.logger import get_logger

logger = get_logger(__name__)

class OpenRouterProvider(plugin.LLMProvider):

    def __init__(self):
        super().__init__()

    def config(self, config: dict) -> None:
        model = config.get("model", "z-ai/glm-5.2")
        self.delegate = OpenRouterProviderImpl("OpenRouter", "OPENROUTER_API_KEY",
                                               model, "https://openrouter.ai/api/v1")

    def chat(self, prompt: str, max_tokens: int = 6000, reasoning_mode: str = "medium") -> str:
        return self.delegate.chat(prompt, max_tokens, reasoning_mode)

def loadOmegaClawPlugin():
    plugin.registerLLMProvider("OpenRouter", OpenRouterProvider())


_BOOL_TRUE = ("true", "1", "yes", "on")
_BOOL_FALSE = ("false", "0", "no", "off")

# One INFO line per process the first time routing is applied, so
# privacy-conscious deployments can verify their constraints are active;
# one WARNING per unparseable variable (not per request).
_routing_logged = False
_warned_vars = set()


def _env_flag(name: str) -> Optional[bool]:
    """Parse a boolean environment variable; None when unset or empty.

    Unrecognized values are treated as false with a warning rather than
    silently — OPENROUTER_ZDR is a privacy guardrail, and a typo that
    silently disabled it would be worse than a loud request change.
    """
    raw = os.environ.get(name)
    if raw is None:
        return None
    value = raw.strip().strip('"').lower()
    if not value:
        return None
    if value in _BOOL_TRUE:
        return True
    if value in _BOOL_FALSE:
        return False
    if name not in _warned_vars:
        _warned_vars.add(name)
        logger.warning(f"[OPENROUTER_ROUTING] unrecognized boolean {name}={raw!r}; treating as false")
    return False


def _provider_routing_from_env() -> Dict[str, Any]:
    """Build OpenRouter's `provider` routing object from the environment.

    https://openrouter.ai/docs/features/provider-routing

    - OPENROUTER_ZDR: restrict routing to zero-data-retention endpoints.
    - OPENROUTER_PROVIDER_ORDER: comma-separated provider list to try in order.
    - OPENROUTER_ALLOW_FALLBACKS: allow falling back beyond the order list.
    - OPENROUTER_REQUIRE_PARAMETERS: only route to endpoints supporting all
      request parameters.

    Each variable contributes its key only when set and non-empty; with none
    set the returned dict is empty and the request body stays byte-identical
    to current behavior (no `provider` key at all).
    """
    routing: Dict[str, Any] = {}

    zdr = _env_flag("OPENROUTER_ZDR")
    if zdr is not None:
        routing["zdr"] = zdr

    order_raw = os.environ.get("OPENROUTER_PROVIDER_ORDER", "")
    order = [
        slug
        for slug in (item.strip().strip('"').strip() for item in order_raw.split(","))
        if slug
    ]
    if order:
        routing["order"] = order

    allow_fallbacks = _env_flag("OPENROUTER_ALLOW_FALLBACKS")
    if allow_fallbacks is not None:
        routing["allow_fallbacks"] = allow_fallbacks

    require_parameters = _env_flag("OPENROUTER_REQUIRE_PARAMETERS")
    if require_parameters is not None:
        routing["require_parameters"] = require_parameters

    return routing


class OpenRouterProviderImpl(llm.AIProvider):
    """OpenRouter provider with reasoning mode enabled (reasoning tokens excluded from the response)."""

    def _create_client(self) -> Optional[openai.OpenAI]:
        """Create OpenRouter client from environment."""
        proxy_url = os.environ.get("GATEWAY_URL")
        if proxy_url:
            base_url = f"{proxy_url.rstrip('/')}/openrouter/"
            logger.info(f"[OpenRouterProviderImpl._create_client]: Connecting via proxy: {base_url}")
            return openai.OpenAI(
                    api_key="proxy",
                    base_url=base_url,
                    )
        if self._var_name in os.environ:
            return openai.OpenAI(api_key=os.environ.get(self._var_name), base_url=self._base_url)

        return None

    def _openrouter_extra_body(self, content: str, max_tokens: int) -> Dict[str, Any]:
        sysmsg, _ = llm._split_system_user(content)
        body = {
            "reasoning": {
                "enabled": True,
                "max_tokens": max_tokens,
                "exclude": True,
            }
        }

        # Helps OpenRouter sticky-route requests for better cache locality.
        # Keep this stable per agent/session.
        session_id = os.environ.get("OPENROUTER_SESSION_ID")
        if not session_id and sysmsg:
            session_id = llm._stable_cache_key("openrouter", self._model_name, sysmsg)

        if session_id:
            body["session_id"] = session_id[:256]

        model = self._model_name.lower()

        # OpenRouter supports top-level cache_control for Anthropic Claude routes.
        if model.startswith("anthropic/"):
            body["cache_control"] = {
                "type": "ephemeral",
                "ttl": os.environ.get("OPENROUTER_CACHE_TTL", "5m"),
            }

        # Optional provider routing (e.g. enforce zero-data-retention
        # endpoints). With no OPENROUTER_* routing variables set, the body
        # is unchanged.
        routing = _provider_routing_from_env()
        if routing:
            body["provider"] = routing
            global _routing_logged
            if not _routing_logged:
                logger.info(f"[OPENROUTER_ROUTING] provider routing active: {routing}")
                _routing_logged = True

        return body


    def chat(self, content: str, max_tokens: int = 6000, reasoning: str = "medium", **kwargs) -> str:
        extra_body = llm._merge_dicts(
            self._openrouter_extra_body(content, max_tokens),
            kwargs.pop("extra_body", None),
        )

        return super().chat(
            content=content,
            max_tokens=max_tokens,
            reasoning=reasoning,
            extra_body=extra_body,
            **kwargs,
        )
