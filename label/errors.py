"""Shared exceptions for paid dispatch, independent of CLI module execution."""


class DispatchError(RuntimeError):
    """A paid request that returned no completion.

    verified_unpaid is True only when the request provably cost nothing: it never left the machine (the connection
    or the upload failed before the provider had the whole request), or the provider answered with an error status
    instead of a completion, or with one of its refusals inside a 200 reply (label/harness.py REFUSED_IN_REPLY).
    Every other failure (a timeout or reset after the request was sent, a gateway timeout, any other 200 with no
    completion) is unknown and keeps its reservation.

    client_timeout is True when our own client gave up: the connection carried no bytes for longer than any live
    reply can be silent (label/harness.py SILENT_CONNECTION_LIMIT_S), so we closed it as dead. It is never the
    provider's failure, and the run record names it apart from one."""

    def __init__(self, message, *, http_status=None, verified_unpaid=False, rejection_code=None, stage=None,
                 client_timeout=False):
        super().__init__(message)
        self.http_status = http_status
        self.rejection_code = rejection_code
        self.verified_unpaid = verified_unpaid is True
        self.stage = stage
        self.client_timeout = client_timeout is True


# OpenRouter's error.metadata.limit_source on a 403 that a budget cap refused before any provider ran
# (https://openrouter.ai/docs/api-reference/limits): a guardrail budget, a workspace budget or the key's own limit
BUDGET_CAP_SOURCES = frozenset({'openrouter_guardrail_budget', 'openrouter_workspace_budget', 'openrouter_key_limit'})


class KeyExhausted(DispatchError):
    """A key that is out of credit, at its budget cap or revoked. Only an explicit first-attempt HTTP rejection proves
    an unpaid, replay-safe refusal."""

    def __init__(self, message, *, http_status=None, first_attempt=False, rejection_code=None):
        super().__init__(message, http_status=http_status, rejection_code=rejection_code,
                         verified_unpaid=(type(http_status) is int and first_attempt is True
                                          and (http_status in (401, 402)
                                               or http_status == 429 and rejection_code == 'insufficient_quota'
                                               or http_status == 403 and rejection_code in BUDGET_CAP_SOURCES)),
                         stage='rejected')

    @property
    def out_of_credit(self) -> bool:
        """Out of credit or at a budget cap, which a top-up or the cap's reset ends, unlike a revoked key (401)."""
        return self.http_status in (402, 403) or self.rejection_code == 'insufficient_quota'


class CreditExhausted(KeyExhausted):
    """Every key of the run is retired and at least one ran out of credit or reached its budget cap: an outage, not a
    failure of the units. Raised before a unit is sent, so it is never billed and never retried in the process; the run
    stops sending and exits CREDIT_EXHAUSTED_EXIT (75) so its caller relaunches it later."""

    def __init__(self, message):
        DispatchError.__init__(self, message, verified_unpaid=True, stage='rejected')


class Truncated(RuntimeError):
    """A billed reply cut off at the output limit, carrying the episode cost."""

    def __init__(self, message: str, cost: float):
        super().__init__(message)
        self.cost = cost


class SpendCap(RuntimeError):
    """The final request cannot fit under the remaining batch budget."""
