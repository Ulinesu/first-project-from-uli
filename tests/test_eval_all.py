"""Synthetic tests of the shared evaluator; no real data, training or GPU."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch
import cv2
from src.eval_all import preprocess, inference, matching, evaluate


@pytest.fixture(scope="module")
def metric_api():
    from ultralytics.utils.nms import non_max_suppression
    from ultralytics.utils.metrics import ap_per_class, box_iou
    from ultralytics.engine.validator import BaseValidator
    state=SimpleNamespace(iouv=torch.linspace(.5,.95,10))
    matcher=lambda pred,gt,iou: BaseValidator.match_predictions(state,pred,gt,iou)
    return non_max_suppression, ap_per_class, box_iou, matcher


def test_letterbox_exact_shape_and_padding():
    img=np.full((100,200,3),10,dtype=np.uint8)
    tensor,meta=preprocess(img,torch.device("cpu"),cv2,np,torch)
    assert tensor.shape==(1,3,640,640)
    assert meta==(200,100,3.2,3.2,0,160)
    assert float(tensor[0,0,0,0])==pytest.approx(114/255)
    assert float(tensor[0,0,320,320])==pytest.approx(10/255)


class DummyNetwork:
    def __init__(self,family):
        self.family=family
    def __call__(self,x):
        # x,y,w,h from a 200x100 image in square letterbox,
        # plus four scores. For v5, objectness times class probability
        # gives the same decoded confidence as native v8.
        coords=torch.tensor([[320.,320.,160.,96.]],device=x.device)
        scores=torch.tensor([[.9,0.,0.,0.]],device=x.device)
        if self.family=="v5":
            return torch.cat((coords,torch.ones(1,1,device=x.device),scores),dim=1)[None]
        return torch.cat((coords,scores),dim=1).T[None]


def test_native_v5_v8_conversion_same_nms_and_original_coordinates(metric_api):
    nms,_,_,_=metric_api
    image=np.zeros((100,200,3),dtype=np.uint8)
    results=[]
    for family in ("v5","v8"):
        pred,shape=inference(DummyNetwork(family),family,image,torch.device("cpu"),torch,cv2,np,nms)
        assert shape==(200,100) and pred.shape==(1,6)
        assert pred[0,:4].tolist()==pytest.approx([75.,35.,125.,65.])
        assert pred[0,4].item()==pytest.approx(.9)
        assert pred[0,5].item()==0
        results.append(pred)
    torch.testing.assert_close(*results)


def test_known_matching_no_wrong_class_or_extra_box(metric_api):
    _,_,box_iou,matcher=metric_api
    gt=torch.tensor([[10.,10.,30.,30.]])
    gt_cls=torch.tensor([0.])
    det=torch.tensor([[10.,10.,30.,30.,.9,0.],[10.,10.,30.,30.,.95,1.]])
    got=matching(det,gt,gt_cls,torch,matcher,box_iou)
    assert got.shape==(2,10)
    assert bool(got[0].all()) and not bool(got[1].any())


def test_perfect_four_class_evaluation_and_fixed_threshold(tmp_path,metric_api):
    nms,ap,box_iou,matcher=metric_api
    img=np.zeros((640,640,3),dtype=np.uint8)
    path=tmp_path/"synthetic.png"
    assert cv2.imwrite(str(path),img)
    centers=np.array([[.2,.2],[.8,.2],[.2,.8],[.8,.8]],dtype=np.float32)
    labels=np.concatenate((np.arange(4,dtype=np.float32)[:,None], centers,np.ones((4,2),dtype=np.float32)*.1),axis=1)
    class FourPerfect:
        def __call__(self,x):
            coords=torch.tensor(labels[:,1:]*640,device=x.device)
            scores=torch.eye(4,device=x.device)*.9
            return torch.cat((coords,scores),dim=1).T[None]
    result=evaluate(FourPerfect(),"v8",[(path,labels)],torch.device("cpu"),torch,cv2,np,nms,ap,matcher,box_iou,"mock","synthetic")
    assert result["images"]==1 and result["gt_boxes"]==4
    assert result["precision"]==1 and result["recall"]==1 and result["f1"]==1
    assert result["map50"]>0.99 and result["map50_95"]>0.99
    assert all(r["tp_conf25"]==1 and r["fp_conf25"]==0 for r in result["per_class"])
