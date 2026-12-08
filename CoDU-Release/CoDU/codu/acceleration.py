try:
    from numba import njit
except ImportError:
    NUMBA_AVAILABLE = False

    def njit(*args, **kwargs):
        def decorator(function):
            return function
        return decorator
else:
    NUMBA_AVAILABLE = True
