"""DynoSAM evaluation utilities.

Kept free of import side effects so lightweight modules (e.g. runner,
filesystem_utils) can be imported without pulling in evo/matplotlib plotting,
which requires a display backend. The default plotting style is applied by
evaluation_lib, which is the module that produces plots.
"""
