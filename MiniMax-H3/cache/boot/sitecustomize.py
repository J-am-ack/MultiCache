import os
if os.environ.get("H3_CACHE_CONFIG"):
    from h3_cache_hook import install
    install()
