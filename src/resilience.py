"""Process-local circuit breakers, independent of the financial request ledger."""
import os
from threading import Lock
from time import monotonic

from src.observability import circuit_state


class CircuitOpen(RuntimeError):
    code = "circuit_open"


class Circuit:
    def __init__(self, backend, threshold=5, cooldown=30, clock=monotonic):
        if not 1<=threshold<=100 or not 1<=cooldown<=3600:
            raise ValueError("Invalid circuit settings")
        self.backend=backend
        self.threshold=threshold
        self.cooldown=cooldown
        self.clock=clock
        self.lock=Lock()
        self.failures=0
        self.open_until=None
        self.probe=False
        self.epoch=0

    def _enter(self):
        with self.lock:
            if self.open_until is not None:
                if self.clock()<self.open_until or self.probe:
                    raise CircuitOpen("Provider temporarily unavailable")
                self.probe=True
                circuit_state(self.backend,2)
                return self.epoch,True
            circuit_state(self.backend,0)
            return self.epoch,False

    def _complete(self, ticket, failed, responsive):
        epoch,probe=ticket
        with self.lock:
            if epoch!=self.epoch:
                return
            if probe:
                self.probe=False
            if responsive:
                self.open_until=None
                self.failures=0
                circuit_state(self.backend,0)
            elif failed or probe:
                self.failures+=1
                if probe or self.failures>=self.threshold:
                    self.epoch+=1
                    self.open_until=self.clock()+self.cooldown
                    circuit_state(self.backend,1)
            else:
                self.failures=0

    def run(self, action, *, cached=None):
        ticket=self._enter()
        try:
            result=action()
        except BaseException as error:
            code=getattr(error,"code","")
            temporary=code in {"timeout","connection","http_429","http_500","http_502","http_503","http_504",
                               "invalid_json","usage","finish"}
            # A user or configuration rejection does not establish provider recovery.
            self._complete(ticket,temporary,False)
            raise
        if cached is not None and cached(result):
            # A local answer cannot establish that the provider recovered.
            with self.lock:
                if ticket[0] == self.epoch and ticket[1]:
                    self.probe = False
                    circuit_state(self.backend, 1)
        else:
            self._complete(ticket,False,True)
        return result


def provider_circuit(backend):
    return Circuit(backend, int(os.getenv("RKMMP_LLM_BREAKER_THRESHOLD","5")),
                   int(os.getenv("RKMMP_LLM_BREAKER_COOLDOWN","30")))
