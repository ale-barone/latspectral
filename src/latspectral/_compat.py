"""
Resampled data objects, such as labc's DataStats.

Functions in this package take numpy arrays: (T,) for one set of
values, or (1+n, T) with the central value in row 0 and n resamples in
rows 1, ..., n, as labc stores them. Objects such as DataStats are
converted outside, for example with labc's decorator:

    from labc.data import dataStats_vectorized_args
    eval_datastats = dataStats_vectorized_args(linear_solver.eval)
    cheb_matrix_elements = eval_datastats(correlator)

The decorator converts only positional arguments.
"""

# TODO: a decorator, so that functions also accept resampled objects
# directly. Ideas:
# 1. The class converts itself, with two methods: to_array(), giving
#    the (1+n, ...) array, and from_array(data), giving a new object
#    like itself. Any class with both works, with no registration.
# 2. A registry, register(cls, to_array, from_array), also for classes
#    one cannot change.
# 3. labc's dataStats_vectorized_args for labc objects, found through
#    sys.modules so that labc is never imported, with a clear error if
#    labc no longer has it.
