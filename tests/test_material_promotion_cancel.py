"""Promotion cancellation must not change the supplied source geometry."""
from importlib.util import find_spec

import pytest
from anygeometry import to_dict
from anymesher import generate_hybrid_mesh_result
from test_qf_nurbs_s0_characterisation import nurbs_patch
from test_qf_nurbs_s2_route import request


@pytest.mark.skipif(find_spec("anygeometry._quadratic_source_cells") is None,
                    reason="geometry provider lacks quadratic source cells")
def test_cancel_at_material_promotion():
    model, _ = nurbs_patch(warp=.01)
    before = to_dict(model)
    stop = RuntimeError("stop")

    def cancel(stage):
        if stage == "NURBS quadratic interior":
            raise stop

    with pytest.raises(RuntimeError) as caught:
        generate_hybrid_mesh_result(model, element_policy="all-quad",
            **request(order="quadratic", target_size=.5, geometry_approximation_error=.08,
                      cancellation_check=cancel))
    assert caught.value is stop and to_dict(model) == before
