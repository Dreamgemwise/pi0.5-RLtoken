from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/"examples/fr3_realtime")]
from examples.fr3_rlt_base40k.preview import CameraPreview
from cartesian_orientation import OrientationLimits,OrientationValidationError,validate_orientation_plan
from examples.fr3_rlt_base40k.rollout import parser


def test_rlt_defaults_are_display_and_25_degrees_without_changing_original_limits():
    args=parser().parse_args(["--run-dir","unused"])
    assert args.display is True
    assert (args.max_orientation_start_deg,args.max_orientation_step_deg,args.max_orientation_replan_deg)==(25.,25.,25.)
    assert OrientationLimits().max_start_angle_deg==5.  # Original entry keeps its contract.
    assert parser().parse_args(["--run-dir","unused","--no-display"]).display is False


def test_reported_10_degree_rejection_is_accepted_but_26_degrees_still_rejected():
    def plan(degrees):
        return np.tile(np.r_[.5,.2,.2,Rotation.from_euler("z",degrees,degrees=True).as_quat(),0.],(50,1))
    kwargs=dict(reference_quaternion=[0,0,0,1],capture_ts=1000.,now_ts=1000.1)
    with pytest.raises(OrientationValidationError):
        validate_orientation_plan(plan(10.328),**kwargs,limits=OrientationLimits())
    configured=OrientationLimits(25.,25.,25.,.5)
    metrics=validate_orientation_plan(plan(10.328),**kwargs,limits=configured)
    assert metrics["limits"]["max_replan_angle_deg"]==25.
    with pytest.raises(OrientationValidationError,match="26.000deg > 25deg"):
        validate_orientation_plan(plan(26.),**kwargs,limits=configured)


def test_preview_labels_two_views_and_preserves_inference_rgb():
    front=np.full((72,128,3),[230,50,10],np.uint8)
    wrist=np.full((72,128,3),[20,90,200],np.uint8)
    before=(front.copy(),wrist.copy())
    image=CameraPreview.panel((front,None),(wrist,None),"IDLE")
    assert image.shape==(440,1280,3)
    np.testing.assert_array_equal(image[60,50],[10,50,230])
    np.testing.assert_array_equal(image[60,690],[200,90,20])
    np.testing.assert_array_equal(front,before[0])
    np.testing.assert_array_equal(wrist,before[1])


def test_window_keys_and_close_do_not_need_policy_request(monkeypatch):
    import examples.fr3_rlt_base40k.preview as preview
    images=[]
    monkeypatch.setattr(preview.cv2,"namedWindow",lambda *a:None)
    monkeypatch.setattr(preview.cv2,"resizeWindow",lambda *a:None)
    monkeypatch.setattr(preview.cv2,"imshow",lambda name,image:images.append(image.copy()))
    monkeypatch.setattr(preview.cv2,"getWindowProperty",lambda *a:1)
    monkeypatch.setattr(preview.cv2,"destroyWindow",lambda *a:None)
    monkeypatch.setattr(preview.cv2,"waitKey",lambda *a:ord("o"))
    camera=type("Camera",(),{"latest_with_timestamp":lambda self:(np.zeros((36,64,3),np.uint8),None)})()
    window=CameraPreview()
    assert window.poll(camera,camera,"IDLE")=={"o"}
    assert len(images)==1
    monkeypatch.setattr(preview.cv2,"waitKey",lambda *a:27)
    assert window.poll(camera,camera,"HUMAN")=={"q"}
    window.close()
