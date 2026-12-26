"""Mesher stage checks without changing the callback forwarded to owners."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from .errors import MeshError

_errors = ContextVar('mesher_stage_cancellation_errors', default=None)

# An owner-issued CancellationSignal answers yes or no and runs no caller code.
# A step can therefore run as if nobody could interrupt it, on the same path and
# with the same result, while its signal is kept here and polled in between.
_passive = ContextVar('mesher_passive_cancellation_signal', default=None)

class _StageCancelled(MeshError):
    pass

@contextmanager
def passive_scope(signal):
    token = _passive.set(signal)
    try:
        yield
    finally:
        _passive.reset(token)

def without_passive_signal(function):
    """An independent request inside a curved face step is not stopped by that step's signal."""
    @wraps(function)
    def wrapped(*args, **kwargs):
        if _passive.get() is None:
            return function(*args, **kwargs)
        with passive_scope(None):
            return function(*args, **kwargs)
    return wrapped

def passive_signal():
    return _passive.get()

def poll_passive(phase):
    signal = _passive.get()
    if signal is not None and signal.cancelled:
        raise _StageCancelled(f'{phase} cancelled')

def check_stage(callback, phase):
    if callback is None:
        poll_passive(phase)
        return
    try:
        if callback(phase):
            raise _StageCancelled(f'{phase} cancelled')
    except BaseException as error:
        errors = _errors.get()
        if errors is not None:
            errors.append(error)
        raise

def is_stage_cancellation(error):
    return isinstance(error, _StageCancelled) or any(error is item for item in (_errors.get() or ()))

def preserve_stage_cancellation(error):
    if isinstance(error, _StageCancelled) or any(error is item for item in (_errors.get() or ())):
        raise error

def stage_scope(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        if _errors.get() is not None:
            return function(*args, **kwargs)
        token = _errors.set([])
        try:
            return function(*args, **kwargs)
        finally:
            _errors.reset(token)
    return wrapped
