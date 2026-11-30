"""Opt-in diagnostic bootstrap retaining original Graph031 hooks and source bytes."""
import os

if os.environ.get('SGLANG_XM_STAGING_OBSERVER_ENABLED') == '1':
    try:
        if os.environ.get('SGLANG_XM_GRAPH_OBSERVER_ENABLED') != '1':
            raise ValueError('Staging diagnostic requires original Graph031 observer')
        from xm_graph_observer031 import install_import_hook as install_graph
        install_graph(os.environ['SGLANG_XM_GRAPH_OBSERVER_IDENTITY'])
        from xm_staging_observer157 import install_import_hook as install_staging
        install_staging(os.environ['SGLANG_XM_STAGING_OBSERVER_IDENTITY'])
    except BaseException:
        import traceback
        traceback.print_exc()
        os._exit(78)
