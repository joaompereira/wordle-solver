"""Optional Numba acceleration with pure-Python fallbacks."""

try:
    from numba import njit as compiler_decorator, prange, objmode
except ModuleNotFoundError as error:
    if error.name != "numba":
        raise

    def compiler_decorator(*decorator_args, **decorator_kwargs):
        """Return an identity decorator when Numba is not installed."""
        if (
            len(decorator_args) == 1
            and callable(decorator_args[0])
            and not decorator_kwargs
        ):
            return decorator_args[0]

        def decorate(function):
            """Leave the decorated function unchanged."""
            return function

        return decorate

    from contextlib import nullcontext as objmode
    prange = range
    NUMBA_COMPILER = False
else:
    NUMBA_COMPILER = True


generated_jit = compiler_decorator
